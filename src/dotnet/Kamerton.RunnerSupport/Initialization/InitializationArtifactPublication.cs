using System;
using System.Collections.ObjectModel;
using System.Globalization;
using System.IO;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.RunnerSupport.Initialization;

/// <summary>Shared byte staging and lineage publication over engine-produced initialization artifacts.</summary>
internal static class InitializationArtifactPublication
{
    internal static ArtifactReference CreateTensorPackReference(
        OutputDeclaration declaration,
        ulong byteCount,
        string sha256
    )
    {
        return new ArtifactReference(
            declaration.Name,
            declaration.ContractId,
            declaration.MediaType,
            declaration.Path,
            byteCount.ToString(CultureInfo.InvariantCulture),
            sha256
        );
    }

    /// <summary>Binds the training initialization record to both published TensorPacks.</summary>
    internal static InitializationRecord CreateTrainingRecord(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput,
        OutputDeclaration parameterOutput,
        ulong parameterByteCount,
        string parameterSha256,
        string parameterGenerationId,
        OutputDeclaration optimizerStateOutput,
        ulong optimizerStateByteCount,
        string optimizerStateSha256
    )
    {
        ArtifactReference parameterReference = CreateTensorPackReference(
            parameterOutput,
            parameterByteCount,
            parameterSha256
        );
        ArtifactReference stateReference = CreateTensorPackReference(
            optimizerStateOutput,
            optimizerStateByteCount,
            optimizerStateSha256
        );
        return InitializationRecord.Create(
            modelConfiguration,
            initializationInput,
            parameterReference,
            parameterGenerationId,
            stateReference
        );
    }

    internal static void RequireTensorPackOutput(OutputDeclaration? declaration, string name)
    {
        ArgumentNullException.ThrowIfNull(declaration);
        InitializationRecordValidation.RequirePath(declaration.Path);
        if (
            !string.Equals(declaration.Name, name, StringComparison.Ordinal)
            || !string.Equals(declaration.ContractId, "kamerton:tensorpack:1.0", StringComparison.Ordinal)
            || !string.Equals(declaration.MediaType, "application/vnd.kamerton.tensorpack.v1", StringComparison.Ordinal)
        )
        {
            throw new ArgumentException($"{name} output declaration has an invalid TensorPack identity.");
        }
    }

    /// <summary>Checks both training-initialization outputs, then that they name distinct destinations.</summary>
    internal static void RequireTrainingOutputs(
        OutputDeclaration parameterOutput,
        Stream parameterDestination,
        OutputDeclaration optimizerStateOutput,
        Stream optimizerStateDestination
    )
    {
        RequireTensorPackOutput(parameterOutput, "initial_parameters");
        RequireTensorPackOutput(optimizerStateOutput, "initial_optimizer_state_tensorpack");
        RequireFreshDestination(parameterDestination, nameof(parameterDestination));
        RequireFreshDestination(optimizerStateDestination, nameof(optimizerStateDestination));
        if (
            ReferenceEquals(parameterDestination, optimizerStateDestination)
            || string.Equals(parameterOutput.Path, optimizerStateOutput.Path, StringComparison.Ordinal)
        )
        {
            throw new ArgumentException("Initialization TensorPacks require distinct caller-owned destinations.");
        }
    }

    internal static void RequireFreshDestination(Stream? destination, string parameterName)
    {
        ArgumentNullException.ThrowIfNull(destination, parameterName);
        if (!destination.CanWrite || (destination.CanSeek && (destination.Position != 0 || destination.Length != 0)))
        {
            throw new ArgumentException(
                "Initialization output destination must be writable; "
                    + "a seekable sink must be empty and positioned at zero.",
                parameterName
            );
        }
    }

    internal static void CopyAndDisposeSource(Stream source, Stream destination)
    {
        using (source)
        {
            source.CopyTo(destination);
            destination.Flush();
        }
    }

    internal static ArtifactReference StageParameters(
        Func<Stream> openSource,
        ulong byteCount,
        string sha256,
        Func<string, Stream, ulong, ArtifactReference> stageOutput
    )
    {
        ArtifactReference reference;
        using (Stream source = openSource())
        {
            reference = stageOutput("initial_parameters", source, byteCount);
        }

        return reference.Sha256 == sha256
            ? reference
            : throw new InvalidDataException("Staged initial parameters disagree with their authenticated bytes.");
    }

    internal static ReadOnlyCollection<ArtifactReference> StageGraphRecord(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput,
        ArtifactReference parameters,
        string parameterGenerationId,
        Func<string, Stream, ulong, ArtifactReference> stageOutput
    )
    {
        InitializationRecord record = InitializationRecord.Create(
            modelConfiguration,
            initializationInput,
            parameters,
            parameterGenerationId,
            null
        );
        return Array.AsReadOnly<ArtifactReference>([
            parameters,
            StageRecord(InitializationRecordCodec.Encode(record), stageOutput),
        ]);
    }

    internal static ReadOnlyCollection<ArtifactReference> StageTraining(
        ModelConfiguration modelConfiguration,
        AuthenticatedInitializationInput initializationInput,
        ArtifactReference parameters,
        string parameterGenerationId,
        Func<IOptimizerArtifactStageSet, PayloadIdentity> stageState,
        Func<string, IOptimizerArtifactStageSet, PayloadIdentity, OptimizerStateArtifactSources> completeDump,
        Func<string, Stream, ulong, ArtifactReference> stageOutput
    )
    {
        using RunnerOptimizerArtifactStageSet stage = new();
        PayloadIdentity stateIdentity = stageState(stage);
        ArtifactReference stateReference;
        using (IOptimizerOwnedBoundedByteSource stateSource = stage.Reopen(OptimizerArtifactMember.StateTensorPack))
        using (Stream source = stateSource.OpenSource())
        {
            stateReference = stageOutput("initial_optimizer_state_tensorpack", source, stateIdentity.ByteCount);
        }

        if (stateReference.Sha256 != stateIdentity.Sha256)
        {
            throw new InvalidDataException("Staged initial optimizer state disagrees with its authenticated bytes.");
        }

        InitializationRecord record = InitializationRecord.Create(
            modelConfiguration,
            initializationInput,
            parameters,
            parameterGenerationId,
            stateReference
        );
        ArtifactReference recordReference = StageRecord(InitializationRecordCodec.Encode(record), stageOutput);
        using OptimizerStateArtifactSources sources = completeDump(recordReference.Sha256, stage, stateIdentity);
        using Stream ledgerSource = sources.NeuronResetGenerationLedgerSource.OpenSource();
        ArtifactReference ledgerReference = stageOutput(
            "initial_neuron_reset_ledger",
            ledgerSource,
            sources.NeuronResetGenerationLedgerSource.ByteCount
        );
        using Stream descriptorSource = sources.DescriptorSource.OpenSource();
        ArtifactReference descriptorReference = stageOutput(
            "initial_optimizer_state",
            descriptorSource,
            sources.DescriptorSource.ByteCount
        );
        return Array.AsReadOnly<ArtifactReference>([
            parameters,
            stateReference,
            recordReference,
            ledgerReference,
            descriptorReference,
        ]);
    }

    private static ArtifactReference StageRecord(
        byte[] payload,
        Func<string, Stream, ulong, ArtifactReference> stageOutput
    )
    {
        using MemoryStream source = new(payload, writable: false);
        return stageOutput("initialization_record", source, checked((ulong)payload.Length));
    }
}
