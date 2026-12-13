using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Runner.Executions;
using Kamerton.RunnerSupport;

namespace Kamerton.Optimized.Runner.Training;

/// <summary>
/// Authenticates initial or producer-bound state; apply separately joins its existing gradient report.
/// </summary>
internal static class OptimizedTrainingInputs
{
    internal static OptimizedTrainingState<TStorage> Resume<TStorage>(
        OptimizedRunnerDispatchRequest dispatch,
        ConfigurationRecord configuration,
        bool gradientAuthority = false
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        Dictionary<string, ArtifactReference> inputs = dispatch.Request.Inputs.ToDictionary(
            input => input.Name,
            StringComparer.Ordinal
        );
        string path = dispatch.Invocation.RequestPath;
        ArtifactReference descriptor = inputs["optimizer_state"];
        byte[] descriptorBytes = ArtifactPath.ReadAuthenticatedMetadata(path, descriptor);
        OptimizerStateArtifact decoded = OptimizerStateArtifactCodec.Decode(
            descriptorBytes,
            ulong.Parse(descriptor.ByteCount, CultureInfo.InvariantCulture),
            descriptor.Sha256
        );
        RequirePayload(inputs["optimizer_state_tensorpack"], decoded.StateTensorPack);
        RequirePayload(inputs["neuron_reset_ledger"], decoded.NeuronResetGenerationLedger);
        byte[] initialization = ArtifactPath.ReadAuthenticatedMetadata(path, inputs["initialization_record"]);
        ArtifactReference? reset = inputs.GetValueOrDefault("last_reset_event");
        byte[] resetBytes = reset is null ? [] : ArtifactPath.ReadAuthenticatedMetadata(path, reset);
        OptimizedExecution<TStorage> execution = OptimizedExecution.ResumeTraining<TStorage>(
            configuration.ModelConfiguration,
            configuration.ExecutionConfiguration,
            configuration.OptimizerConfiguration!,
            Source(path, inputs["parameters"]),
            inputs["parameters"].Sha256,
            new OptimizerMemoryBoundedByteSource(descriptorBytes),
            descriptor.Sha256,
            Source(path, inputs["optimizer_state_tensorpack"]),
            Source(path, inputs["neuron_reset_ledger"]),
            initialization,
            resetBytes,
            reset?.Sha256
        );
        OptimizedTrainingState<TStorage> owner = execution.TrainingOwner;
        if (!gradientAuthority)
        {
            if (inputs.TryGetValue("parameter_state_report", out ArtifactReference? authority))
            {
                OptimizedParameterAuthority.RequireState(dispatch, configuration, owner.Snapshot, authority);
            }
            else
            {
                RequireInitial(owner.Snapshot, inputs);
            }
        }

        return owner;
    }

    internal static FreezeSelection ReadFreeze(string path, ArtifactReference artifact, ParameterShapePlan plan)
    {
        byte[] payload = ArtifactPath.ReadAuthenticatedMetadata(path, artifact);
        return ReadFreeze(payload, plan);
    }

    internal static FreezeSelection ReadFreeze(byte[] payload, ParameterShapePlan plan)
    {
        using JsonDocument document = JsonDocument.Parse(CanonicalSelection(payload));
        string[] values = RunnerRequestMechanics.ReadFrozenCohortOrdinals(document.RootElement);
        try
        {
            return FreezeSelection.Create(OptimizerCohortLayout.Create(plan), values);
        }
        catch (OptimizerException error)
        {
            throw new ArgumentException("Freeze selection is invalid for the parameter plan.", error);
        }
    }

    internal static byte[] CanonicalSelection(byte[] payload)
    {
        // Preserve the former UTF8Encoding.GetCharCount(byte[]) null-argument boundary.
        ArgumentNullException.ThrowIfNull(payload, "bytes");
        return RunnerRequestMechanics.RequireCanonicalSelectionBytes(
            payload,
            "Selection must contain strict UTF-8.",
            "Selection must contain exact RFC 8785 bytes."
        );
    }

    private static void RequireInitial<TStorage>(
        OptimizedTrainingSnapshot<TStorage> state,
        Dictionary<string, ArtifactReference> inputs
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        InitializationRecord record = state.InitializationRecord;
        if (
            state.OptimizerState.CohortAges.UpdateCount != 0
            || state.GenerationLedger.NeuronResetGenerationEntries.Count != 0
            || state.Parameters.ParameterGenerationId.Value != record.ParameterGenerationId
            || state.Parameters.Fingerprint.Value != record.ParameterGenerationId
            || record.InitialStateTensorPackOrNull is null
        )
        {
            throw new ArgumentException(
                "Without parameter_state_report, training requires exact authenticated initial state."
            );
        }

        RequireMappedInitial(inputs["parameters"], record.ParameterTensorPack);
        RequireMappedInitial(inputs["optimizer_state_tensorpack"], record.InitialStateTensorPackOrNull);
    }

    private static void RequireMappedInitial(ArtifactReference current, ArtifactReference initial)
    {
        if (
            initial.Name != "initial_" + current.Name
            || current.ContractId != initial.ContractId
            || current.MediaType != initial.MediaType
            || current.ByteCount != initial.ByteCount
            || current.Sha256 != initial.Sha256
        )
        {
            throw new ArgumentException(
                "Current training bytes do not match their authenticated initial state member."
            );
        }
    }

    private static void RequirePayload(ArtifactReference artifact, PayloadIdentity identity)
    {
        if (
            artifact.ByteCount != identity.ByteCount.ToString(CultureInfo.InvariantCulture)
            || artifact.Sha256 != identity.Sha256
        )
        {
            throw new InvalidDataException("Training member disagrees with the authenticated optimizer descriptor.");
        }
    }

    private static OptimizedTrainingSource Source(string requestPath, ArtifactReference artifact)
    {
        string directory = Path.GetDirectoryName(Path.GetFullPath(requestPath))!;
        return new OptimizedTrainingSource(
            Path.GetFullPath(artifact.Path, directory),
            ulong.Parse(artifact.ByteCount, CultureInfo.InvariantCulture)
        );
    }
}

/// <summary>
/// Bounded borrowed source; native codecs authenticate every opened stream before returning an owner.
/// </summary>
internal sealed class OptimizedTrainingSource(string path, ulong byteCount) : IOptimizerBoundedByteSource
{
    public ulong ByteCount { get; } = byteCount;

    public Stream OpenSource()
    {
        return File.OpenRead(path);
    }
}
