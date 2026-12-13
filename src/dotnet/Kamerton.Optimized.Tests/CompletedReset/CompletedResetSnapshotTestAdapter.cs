using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.Security.Cryptography;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Tests.CompletedReset;

/// <summary>Maps actual dotnet_optimized reset state into the diagnostics-owned immutable snapshot schema.</summary>
internal static class CompletedResetSnapshotTestAdapter
{
    internal static CompletedResetStateSnapshot Create(
        AdmittedConfiguration configuration,
        ParameterShapePlan parameterPlan,
        IOptimizerParameterSource parameters,
        OptimizerState state,
        NeuronResetGenerationLedger ledger,
        ReadOnlySpan<byte> ledgerPayload,
        InitializationRecord initializationRecord,
        NeuronResetCandidate? candidate
    )
    {
        CompletedResetParameterSnapshot[] parameterSnapshots = new CompletedResetParameterSnapshot[parameterPlan.Count];
        for (int parameterIndex = 0; parameterIndex < parameterSnapshots.Length; parameterIndex++)
        {
            ParameterShapeDescriptor descriptor = parameterPlan[parameterIndex];
            float[] parameterValues = new float[checked((int)descriptor.Shape.ElementCount)];
            parameters.CopyParameterBlock(parameterIndex, 0, parameterValues);
            OptimizerParameterMomentState momentState = state.Payload[parameterIndex];
            parameterSnapshots[parameterIndex] = new CompletedResetParameterSnapshot(
                descriptor.Name.CanonicalName,
                Dimensions(descriptor),
                Binary32(parameterValues),
                Moment(momentState.FirstMoment),
                Moment(momentState.SecondMoment)
            );
        }

        byte[] ledgerBytes = ledgerPayload.ToArray();
        CompletedResetLedgerEntrySnapshot[] ledgerEntries = Entries(ledger);
        CompletedResetLedgerSnapshot ledgerSnapshot = new(
            ledger.InitializationEventIdentitySha256,
            ledgerEntries,
            ledgerBytes,
            Hash(ledgerBytes)
        );
        return new CompletedResetStateSnapshot(
            CompletedResetStateSnapshot.SchemaId,
            configuration.ConfigurationSha256,
            parameters.GenerationId.Value,
            OptimizerVariantContract.GetId(state.OptimizerVariant),
            parameterSnapshots,
            new CompletedResetCohortSnapshot(
                Binary32(state.CohortAges.FirstBetaProduct),
                Binary32(state.CohortAges.SecondBetaProduct),
                state.CohortAges.UpdateCount
            ),
            ledgerSnapshot,
            initializationRecord,
            candidate is null ? null : Event(candidate)
        );
    }

    internal static CompletedResetBinary32Payload Binary32(IReadOnlyList<int> bits)
    {
        int[] captured = new int[bits.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = bits[index];
        }

        return new CompletedResetBinary32Payload(captured, Hash(captured));
    }

    internal static CompletedResetMomentSnapshot Moment(OptimizerMomentStorage source)
    {
        return source switch
        {
            Binary32MomentStorage binary32 => new CompletedResetMomentSnapshot(
                CompletedResetValidationPrimitives.Binary32Representation,
                Binary32(binary32.Values),
                Codes: null,
                Scales: null
            ),
            BlockwiseQ8MomentStorage q8 => new CompletedResetMomentSnapshot(
                CompletedResetValidationPrimitives.BlockwiseQ8Representation,
                Binary32: null,
                Bytes(q8.Codes),
                Binary32(q8.Scales)
            ),
            _ => throw new InvalidOperationException(
                "Completed-reset test snapshot encountered an unknown moment representation."
            ),
        };
    }

    internal static string Hash(ReadOnlySpan<byte> bytes)
    {
        return Convert.ToHexStringLower(SHA256.HashData(bytes));
    }

    private static CompletedResetBinary32Payload Binary32(ReadOnlySpan<float> values)
    {
        int[] bits = new int[values.Length];
        for (int index = 0; index < bits.Length; index++)
        {
            bits[index] = BitConverter.SingleToInt32Bits(values[index]);
        }

        return new CompletedResetBinary32Payload(bits, Hash(bits));
    }

    private static CompletedResetBytePayload Bytes(ReadOnlySpan<byte> values)
    {
        byte[] captured = values.ToArray();
        return new CompletedResetBytePayload(captured, Hash(captured));
    }

    private static ulong[] Dimensions(ParameterShapeDescriptor descriptor)
    {
        ulong[] dimensions = new ulong[descriptor.Shape.Rank];
        for (int index = 0; index < dimensions.Length; index++)
        {
            dimensions[index] = descriptor.Shape[index];
        }

        return dimensions;
    }

    private static CompletedResetLedgerEntrySnapshot[] Entries(NeuronResetGenerationLedger ledger)
    {
        CompletedResetLedgerEntrySnapshot[] entries = new CompletedResetLedgerEntrySnapshot[
            ledger.NeuronResetGenerationEntries.Count
        ];
        for (int index = 0; index < entries.Length; index++)
        {
            NeuronResetGenerationEntry entry = ledger.NeuronResetGenerationEntries[index];
            entries[index] = new CompletedResetLedgerEntrySnapshot(
                entry.BlockNumber,
                entry.IntermediateIndex,
                entry.NeuronResetGeneration
            );
        }

        return entries;
    }

    private static CompletedResetEventSnapshot Event(NeuronResetCandidate candidate)
    {
        NeuronResetEvent source = candidate.ResetEvent;
        CompletedResetEventSliceSnapshot[] slices = new CompletedResetEventSliceSnapshot[source.SelectedSlices.Count];
        for (int index = 0; index < slices.Length; index++)
        {
            NeuronResetEventSlice slice = source.SelectedSlices[index];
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

        byte[] payload = candidate.EventPayload.ToArray();
        return new CompletedResetEventSnapshot(
            source.ActionIdentitySha256,
            source.InitializationEventIdentitySha256,
            source.PolicyIdentitySha256,
            source.ParameterSeed,
            OptimizerVariantContract.GetId(source.OptimizerVariant),
            slices,
            source.PreParameterGenerationId,
            source.PostParameterGenerationId,
            source.PreNeuronResetGenerationLedgerSha256,
            source.PostNeuronResetGenerationLedgerSha256,
            payload,
            Hash(payload)
        );
    }

    private static string Hash(int[] bits)
    {
        byte[] bytes = new byte[checked(bits.Length * sizeof(int))];
        for (int index = 0; index < bits.Length; index++)
        {
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(index * sizeof(int), sizeof(int)), bits[index]);
        }

        return Hash(bytes);
    }
}
