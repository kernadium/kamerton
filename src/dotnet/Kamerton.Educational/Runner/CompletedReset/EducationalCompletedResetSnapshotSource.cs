using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Educational.Engine.Parameter;
using Kamerton.Educational.Optimizer.Muon;
using Kamerton.Educational.Optimizer.State;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Runner.Training;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Runner.CompletedReset;

/// <summary>Runner adapter that admits concrete state before projecting a primitive schema.</summary>
internal sealed class EducationalCompletedResetSnapshotSource : IReadOnlyCompletedResetSnapshotSource
{
    private readonly AdmittedConfiguration configuration;
    private readonly ParameterShapePlan parameterPlan;
    private readonly EducationalTrainingSnapshot snapshot;

    internal EducationalCompletedResetSnapshotSource(
        AdmittedConfiguration configuration,
        EducationalTrainingSnapshot snapshot
    )
    {
        this.configuration = configuration ?? throw new ArgumentNullException(nameof(configuration));
        this.snapshot = snapshot ?? throw new ArgumentNullException(nameof(snapshot));
        parameterPlan = ParameterShapePlan.Create(configuration.ModelConfiguration);
    }

    public CompletedResetStateSnapshot CaptureAuthenticated()
    {
        try
        {
            OptimizerConfiguration optimizer = configuration.OptimizerConfiguration
                ?? throw new OptimizerException("Completed-reset snapshot requires an optimizer configuration.");
            OptimizerParameterInventory inventory = OptimizerParameterInventory.Authenticate(
                parameterPlan,
                new OptimizerParameterSourceAdapter(snapshot.Parameters)
            );
            OptimizerState state = OptimizerStateAdmission.Authenticate(
                parameterPlan,
                optimizer.OptimizerVariant,
                inventory.GenerationId,
                snapshot.OptimizerState
            );
            AuthenticateLedgerAndEvent();
            CompletedResetParameterSnapshot[] parameters = CaptureParameters(state);
            return new CompletedResetStateSnapshot(
                CompletedResetStateSnapshot.SchemaId,
                configuration.ConfigurationSha256,
                inventory.GenerationId.Value,
                OptimizerVariantContract.GetId(state.OptimizerVariant),
                parameters,
                new CompletedResetCohortSnapshot(
                    CaptureBinary32(state.CohortAges.FirstBetaProduct),
                    CaptureBinary32(state.CohortAges.SecondBetaProduct),
                    state.CohortAges.UpdateCount
                ),
                CaptureLedger(),
                snapshot.InitializationRecord,
                CaptureEvent()
            );
        }
        catch (DiagnosticException)
        {
            throw;
        }
        catch (Exception error) when (error is OptimizerException or ParameterRegistryException or OverflowException)
        {
            throw new DiagnosticException(
                CompletedResetValidationRule.SnapshotAuthority,
                "Completed-reset snapshot failed full state admission.",
                error
            );
        }
    }

    private CompletedResetParameterSnapshot[] CaptureParameters(OptimizerState state)
    {
        CompletedResetParameterSnapshot[] captured = new CompletedResetParameterSnapshot[parameterPlan.Count];
        for (int parameterIndex = 0; parameterIndex < captured.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            ParameterRegistryEntry parameter = snapshot.Parameters[parameterIndex];
            OptimizerParameterMomentState moments = state.Payload[parameterIndex];
            captured[parameterIndex] = !moments.HasSecondMoment
                ? new CompletedResetParameterSnapshot(
                    descriptor.Name.CanonicalName,
                    descriptor.Shape.Dimensions,
                    CaptureBinary32(parameter.Tensor.GetReadOnlyStorage<float>()),
                    CaptureMoment(moments.FirstMoment)
                )
                : new CompletedResetParameterSnapshot(
                    descriptor.Name.CanonicalName,
                    descriptor.Shape.Dimensions,
                    CaptureBinary32(parameter.Tensor.GetReadOnlyStorage<float>()),
                    CaptureMoment(moments.FirstMoment),
                    CaptureMoment(moments.SecondMoment)
                );
        }

        return captured;
    }

    private static CompletedResetMomentSnapshot CaptureMoment(OptimizerMomentStorage moment)
    {
        return moment switch
        {
            MuonBinary32MomentumStorage momentum => new CompletedResetMomentSnapshot(
                "binary32",
                CaptureBinary32(momentum.Values),
                Codes: null,
                Scales: null
            ),
            MuonMomentumStorage muon => new CompletedResetMomentSnapshot(
                "muon_linear_q8",
                null,
                CaptureBytes(muon.Codes),
                CaptureBinary32(muon.Scales)
            ),
            Binary32MomentStorage binary32 => new CompletedResetMomentSnapshot(
                "binary32",
                CaptureBinary32(binary32.Values),
                Codes: null,
                Scales: null
            ),
            BlockwiseQ8MomentStorage q8 => new CompletedResetMomentSnapshot(
                "blockwise_q8",
                Binary32: null,
                CaptureBytes(q8.Codes),
                CaptureBinary32(q8.Scales)
            ),
            _ => throw new OptimizerException("Completed-reset snapshot found an unregistered moment representation."),
        };
    }

    internal static CompletedResetBinary32Payload CaptureBinary32(ReadOnlySpan<float> values)
    {
        int[] bits = new int[values.Length];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = BitConverter.SingleToInt32Bits(values[index]);
        }

        byte[] canonicalPayload = OptimizerStateRecordPayload.EncodeBinary32(values);
        return new CompletedResetBinary32Payload(bits, Convert.ToHexStringLower(SHA256.HashData(canonicalPayload)));
    }

    internal static CompletedResetBytePayload CaptureBytes(ReadOnlySpan<byte> values)
    {
        byte[] captured = values.ToArray();
        return new CompletedResetBytePayload(captured, Convert.ToHexStringLower(SHA256.HashData(captured)));
    }

    private CompletedResetLedgerSnapshot CaptureLedger()
    {
        IReadOnlyList<NeuronResetGenerationEntry> source = snapshot.GenerationLedger.NeuronResetGenerationEntries;
        CompletedResetLedgerEntrySnapshot[] entries = new CompletedResetLedgerEntrySnapshot[source.Count];
        for (int index = 0; index < entries.Length; index++)
        {
            NeuronResetGenerationEntry entry = source[index];
            entries[index] = new CompletedResetLedgerEntrySnapshot(
                entry.BlockNumber,
                entry.IntermediateIndex,
                entry.NeuronResetGeneration
            );
        }

        return new CompletedResetLedgerSnapshot(
            snapshot.GenerationLedger.InitializationEventIdentitySha256,
            entries,
            snapshot.GenerationLedgerPayload,
            snapshot.GenerationLedgerSha256
        );
    }

    private CompletedResetEventSnapshot? CaptureEvent()
    {
        if (snapshot.LastResetEvent is not NeuronResetEvent resetEvent)
        {
            return null;
        }

        CompletedResetEventSliceSnapshot[] slices = new CompletedResetEventSliceSnapshot[
            resetEvent.SelectedSlices.Count
        ];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetEventSlice slice = resetEvent.SelectedSlices[index];
            slices[index] = new CompletedResetEventSliceSnapshot(
                slice.BlockNumber,
                slice.IntermediateIndex,
                slice.UpdateCohortOrdinal,
                slice.NeuronResetGeneration,
                slice.UpProjectionRowSha256,
                slice.GateProjectionRowSha256,
                slice.DownProjectionColumnSha256
            );
        }

        return new CompletedResetEventSnapshot(
            resetEvent.ActionIdentitySha256,
            resetEvent.InitializationEventIdentitySha256,
            resetEvent.PolicyIdentitySha256,
            resetEvent.ParameterSeed,
            OptimizerVariantContract.GetId(resetEvent.OptimizerVariant),
            slices,
            resetEvent.PreParameterGenerationId,
            resetEvent.PostParameterGenerationId,
            resetEvent.PreNeuronResetGenerationLedgerSha256,
            resetEvent.PostNeuronResetGenerationLedgerSha256,
            snapshot.LastResetEventPayload,
            snapshot.LastResetEventSha256!
        );
    }

    private void AuthenticateLedgerAndEvent()
    {
        byte[] ledgerPayload = NeuronResetGenerationLedgerCodec.Encode(parameterPlan, snapshot.GenerationLedger);
        if (
            !ledgerPayload.AsSpan().SequenceEqual(snapshot.GenerationLedgerPayload)
            || !string.Equals(
                NeuronResetGenerationLedgerCodec.Hash(ledgerPayload),
                snapshot.GenerationLedgerSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Completed-reset ledger fields, bytes, and digest disagree.");
        }

        if (snapshot.LastResetEvent is null)
        {
            if (!snapshot.LastResetEventPayload.IsEmpty || snapshot.LastResetEventSha256 is not null)
            {
                throw new OptimizerException("Completed-reset snapshot carries orphaned event evidence.");
            }

            return;
        }

        byte[] eventPayload = NeuronResetEventCodec.Encode(snapshot.LastResetEvent);
        if (
            !eventPayload.AsSpan().SequenceEqual(snapshot.LastResetEventPayload)
            || !string.Equals(
                NeuronResetEventCodec.Hash(eventPayload),
                snapshot.LastResetEventSha256,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Completed-reset event fields, bytes, and digest disagree.");
        }
    }
}
