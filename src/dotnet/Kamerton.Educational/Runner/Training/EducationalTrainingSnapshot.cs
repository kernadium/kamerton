using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;

namespace Kamerton.Educational.Runner.Training;

/// <summary>One complete immutable engine-and-optimizer state visible to runner readers.</summary>
internal sealed class EducationalTrainingSnapshot
{
    private readonly byte[] generationLedgerPayload;
    private readonly byte[] resetEventPayload;

    private EducationalTrainingSnapshot(
        ParameterRegistry parameters,
        OptimizerState optimizerState,
        InitializationRecord initializationRecord,
        string sourceConfigurationSha256,
        NeuronResetGenerationLedger generationLedger,
        ReadOnlySpan<byte> generationLedgerPayload,
        string generationLedgerSha256,
        NeuronResetEvent? resetEvent,
        ReadOnlySpan<byte> resetEventPayload,
        string? resetEventSha256
    )
    {
        Parameters = parameters;
        OptimizerState = optimizerState;
        InitializationRecord = initializationRecord;
        SourceConfigurationSha256 = sourceConfigurationSha256;
        GenerationLedger = generationLedger;
        this.generationLedgerPayload = generationLedgerPayload.ToArray();
        GenerationLedgerSha256 = generationLedgerSha256;
        LastResetEvent = resetEvent;
        this.resetEventPayload = resetEventPayload.ToArray();
        LastResetEventSha256 = resetEventSha256;
    }

    internal NeuronResetGenerationLedger GenerationLedger { get; }

    internal ReadOnlySpan<byte> GenerationLedgerPayload => generationLedgerPayload;

    internal string GenerationLedgerSha256 { get; }

    internal OptimizerState OptimizerState { get; }

    internal InitializationRecord InitializationRecord { get; }

    internal string SourceConfigurationSha256 { get; }

    internal ParameterRegistry Parameters { get; }

    internal NeuronResetEvent? LastResetEvent { get; }

    internal ReadOnlySpan<byte> LastResetEventPayload => resetEventPayload;

    internal string? LastResetEventSha256 { get; }

    internal static EducationalTrainingSnapshot CreateAuthenticated(
        ParameterShapePlan parameterPlan,
        OptimizerConfiguration optimizerConfiguration,
        ParameterRegistry parameters,
        OptimizerState optimizerState,
        InitializationRecord initializationRecord,
        string sourceConfigurationSha256,
        NeuronResetGenerationLedger generationLedger,
        ReadOnlySpan<byte> generationLedgerPayload,
        string generationLedgerSha256,
        NeuronResetEvent? resetEvent,
        ReadOnlySpan<byte> resetEventPayload,
        string? resetEventSha256
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(parameters);
        ArgumentNullException.ThrowIfNull(optimizerState);
        ArgumentNullException.ThrowIfNull(initializationRecord);
        ArgumentNullException.ThrowIfNull(generationLedger);
        ArgumentNullException.ThrowIfNull(generationLedgerSha256);
        _ = OptimizerStateArtifactCodec.RequireSha256(sourceConfigurationSha256, "Source configuration");
        initializationRecord.RequireLineage(
            parameterPlan.ModelConfiguration,
            generationLedger.InitializationEventIdentitySha256
        );
        OptimizerParameterSourceAdapter source = new(parameters);
        OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(parameterPlan, source);
        if (inventory.GenerationId != optimizerState.ParameterGenerationId)
        {
            throw new OptimizerException("Training snapshot parameters and optimizer state disagree on generation.");
        }

        OptimizerState authenticatedState = OptimizerStateAdmission.Authenticate(
            parameterPlan,
            optimizerConfiguration.OptimizerVariant,
            inventory.GenerationId,
            optimizerState
        );
        AuthenticateLedger(parameterPlan, generationLedger, generationLedgerPayload, generationLedgerSha256);
        AuthenticateResetEvent(resetEvent, resetEventPayload, resetEventSha256);
        AuthenticateResetLineage(
            parameterPlan,
            optimizerConfiguration,
            initializationRecord,
            generationLedger,
            generationLedgerSha256,
            resetEvent
        );
        return new EducationalTrainingSnapshot(
            parameters,
            authenticatedState,
            initializationRecord,
            sourceConfigurationSha256,
            generationLedger,
            generationLedgerPayload,
            generationLedgerSha256,
            resetEvent,
            resetEventPayload,
            resetEventSha256
        );
    }

    private static void AuthenticateLedger(
        ParameterShapePlan parameterPlan,
        NeuronResetGenerationLedger ledger,
        ReadOnlySpan<byte> payload,
        string sha256
    )
    {
        byte[] canonicalPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, ledger);
        if (
            !canonicalPayload.AsSpan().SequenceEqual(payload)
            || !string.Equals(NeuronResetGenerationLedgerCodec.Hash(payload), sha256, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Training snapshot reset ledger value, bytes, and SHA-256 disagree.");
        }
    }

    private static void AuthenticateResetEvent(NeuronResetEvent? resetEvent, ReadOnlySpan<byte> payload, string? sha256)
    {
        if (resetEvent is null)
        {
            if (!payload.IsEmpty || sha256 is not null)
            {
                throw new OptimizerException("Training snapshot has reset-event evidence without an event value.");
            }

            return;
        }

        byte[] canonicalPayload = NeuronResetEventCodec.Encode(resetEvent);
        if (
            !canonicalPayload.AsSpan().SequenceEqual(payload)
            || !string.Equals(NeuronResetEventCodec.Hash(payload), sha256, StringComparison.Ordinal)
        )
        {
            throw new OptimizerException("Training snapshot reset-event value, bytes, and SHA-256 disagree.");
        }
    }

    private static void AuthenticateResetLineage(
        ParameterShapePlan plan,
        OptimizerConfiguration optimizerConfiguration,
        InitializationRecord initializationRecord,
        NeuronResetGenerationLedger ledger,
        string ledgerSha256,
        NeuronResetEvent? resetEvent
    )
    {
        if (resetEvent is null)
        {
            if (ledger.NeuronResetGenerationEntries.Count != 0)
            {
                throw new OptimizerException("Checkpoint reset generations require their last reset event.");
            }

            return;
        }

        if (
            !string.Equals(resetEvent.PostNeuronResetGenerationLedgerSha256, ledgerSha256, StringComparison.Ordinal)
            || !string.Equals(
                resetEvent.InitializationEventIdentitySha256,
                ledger.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            || !string.Equals(resetEvent.ParameterSeed, initializationRecord.ParameterSeed, StringComparison.Ordinal)
            || resetEvent.OptimizerVariant != optimizerConfiguration.OptimizerVariant
        )
        {
            throw new OptimizerException(
                "Checkpoint reset event does not bind the saved initialization and generation ledger."
            );
        }

        OptimizerCohortLayout layout = OptimizerCohortLayout.Create(plan);
        foreach (NeuronResetEventSlice slice in resetEvent.SelectedSlices)
        {
            if (
                slice.NeuronResetGeneration
                    != ledger.GetGenerationOrZero(new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex))
                || slice.UpdateCohortOrdinal
                    != layout.GetIntermediateCohortOrdinal(slice.BlockNumber, checked((ulong)slice.IntermediateIndex))
            )
            {
                throw new OptimizerException("Checkpoint reset slice does not bind its saved generation and cohort.");
            }
        }

        // Optimizer steps preserve this historical event and ledger while changing current parameter bytes.
    }
}
