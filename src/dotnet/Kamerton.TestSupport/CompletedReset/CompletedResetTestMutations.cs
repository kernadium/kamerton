using System;
using System.Collections.Generic;
using System.Text;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Diagnostics.CompletedReset;

namespace Kamerton.TestSupport.CompletedReset;

/// <summary>Shared snapshot-mutation and event-reauthentication helpers for completed-reset tests.</summary>
internal static class CompletedResetTestMutations
{
    internal static CompletedResetStateSnapshot ReplaceMoment(
        CompletedResetStateSnapshot snapshot,
        int index,
        CompletedResetParameterSnapshot parameter,
        CompletedResetMomentSnapshot moment,
        bool first
    )
    {
        CompletedResetParameterSnapshot replacement = new(
            parameter.CanonicalName,
            Copy(parameter.Dimensions),
            parameter.Parameter,
            first ? moment : parameter.FirstMoment,
            first ? parameter.SecondMoment : moment
        );
        return ReplaceParameter(snapshot, index, replacement);
    }

    internal static CompletedResetStateSnapshot ReplaceParameter(
        CompletedResetStateSnapshot snapshot,
        int index,
        CompletedResetParameterSnapshot replacement
    )
    {
        CompletedResetParameterSnapshot[] parameters = Copy(snapshot.Parameters);
        parameters[index] = replacement;
        return Replace(snapshot, parameters: parameters);
    }

    internal static CompletedResetStateSnapshot ReplaceCohorts(
        CompletedResetStateSnapshot snapshot,
        CompletedResetCohortSnapshot cohorts
    )
    {
        return Replace(snapshot, parameters: Copy(snapshot.Parameters), cohorts: cohorts);
    }

    internal static CompletedResetStateSnapshot Replace(
        CompletedResetStateSnapshot source,
        IReadOnlyList<CompletedResetParameterSnapshot>? parameters = null,
        CompletedResetCohortSnapshot? cohorts = null,
        CompletedResetLedgerSnapshot? ledger = null,
        CompletedResetEventSnapshot? resetEvent = null,
        string? optimizerVariantId = null
    )
    {
        return new CompletedResetStateSnapshot(
            source.Schema,
            source.ConfigurationSha256,
            source.ParameterGenerationId,
            optimizerVariantId ?? source.OptimizerVariantId,
            parameters ?? source.Parameters,
            cohorts ?? source.Cohorts,
            ledger ?? source.Ledger,
            source.InitializationRecord,
            resetEvent ?? source.LastResetEvent
        );
    }

    internal static CompletedResetBinary32Payload Binary32(IReadOnlyList<int> bits)
    {
        return new CompletedResetBinary32Payload(Copy(bits), CompletedResetValidationPrimitives.HashBinary32(bits));
    }

    internal static CompletedResetBytePayload Bytes(IReadOnlyList<byte> bytes)
    {
        return new CompletedResetBytePayload(Copy(bytes), CompletedResetValidationPrimitives.HashBytes(bytes));
    }

    internal static int AlternateUnitInterval(int currentBits)
    {
        int half = BitConverter.SingleToInt32Bits(0.5F);
        return currentBits == half ? BitConverter.SingleToInt32Bits(0.25F) : half;
    }

    internal static string AlternateSha256(string current)
    {
        string zeros = new('0', 64);
        return string.Equals(current, zeros, StringComparison.Ordinal) ? new string('1', 64) : zeros;
    }

    internal static TValue[] Copy<TValue>(IReadOnlyList<TValue> source)
    {
        return [.. source];
    }

    internal static CompletedResetEventSnapshot ReauthenticateEvent(
        CompletedResetEventSnapshot source,
        IReadOnlyList<CompletedResetEventSliceSnapshot>? slices = null,
        string? preParameterGenerationId = null,
        string? preLedgerSha256 = null,
        string? postLedgerSha256 = null
    )
    {
        IReadOnlyList<CompletedResetEventSliceSnapshot> selected = slices ?? source.SelectedSlices;
        NeuronResetEventSlice[] authenticatedSlices = new NeuronResetEventSlice[selected.Count];
        for (int index = 0; index < authenticatedSlices.Length; index++)
        {
            CompletedResetEventSliceSnapshot slice = selected[index];
            authenticatedSlices[index] = new NeuronResetEventSlice(
                slice.BlockNumber,
                slice.IntermediateIndex,
                slice.UpdateCohortOrdinal,
                slice.ResetGeneration,
                slice.UpProjectionRowSha256,
                slice.GateProjectionRowSha256,
                slice.DownProjectionColumnSha256
            );
        }

        OptimizerVariant optimizer = source.OptimizerVariantId switch
        {
            "adamw32" => OptimizerVariant.AdamW32,
            "hybrid_blockwise_adamw8bit" => OptimizerVariant.HybridBlockwiseAdamW8Bit,
            _ => throw new InvalidOperationException("Mutation fixture has an unknown optimizer."),
        };
        NeuronResetEvent authenticated = new(
            source.ActionIdentitySha256,
            source.InitializationIdentitySha256,
            source.PolicyIdentitySha256,
            source.ParameterSeed,
            optimizer,
            authenticatedSlices,
            preParameterGenerationId ?? source.PreParameterGenerationId,
            source.PostParameterGenerationId,
            preLedgerSha256 ?? source.PreLedgerSha256,
            postLedgerSha256 ?? source.PostLedgerSha256
        );
        byte[] payload = NeuronResetEventCodec.Encode(authenticated);
        return SnapshotEvent(source, selected, payload, authenticated);
    }

    internal static CompletedResetEventSnapshot SnapshotEvent(
        CompletedResetEventSnapshot source,
        IReadOnlyList<CompletedResetEventSliceSnapshot> slices,
        byte[] payload,
        NeuronResetEvent? authenticated = null
    )
    {
        return new CompletedResetEventSnapshot(
            authenticated?.ActionIdentitySha256 ?? source.ActionIdentitySha256,
            authenticated?.InitializationEventIdentitySha256 ?? source.InitializationIdentitySha256,
            authenticated?.PolicyIdentitySha256 ?? source.PolicyIdentitySha256,
            authenticated?.ParameterSeed ?? source.ParameterSeed,
            source.OptimizerVariantId,
            slices,
            authenticated?.PreParameterGenerationId ?? source.PreParameterGenerationId,
            authenticated?.PostParameterGenerationId ?? source.PostParameterGenerationId,
            authenticated?.PreNeuronResetGenerationLedgerSha256 ?? source.PreLedgerSha256,
            authenticated?.PostNeuronResetGenerationLedgerSha256 ?? source.PostLedgerSha256,
            payload,
            NeuronResetEventCodec.Hash(payload)
        );
    }

    internal static byte[] ReplaceAscii(IReadOnlyList<byte> source, string original, string replacement)
    {
        byte[] result = Copy(source);
        byte[] originalBytes = Encoding.UTF8.GetBytes(original);
        byte[] replacementBytes = Encoding.UTF8.GetBytes(replacement);
        int offset = result.AsSpan().IndexOf(originalBytes);
        if (originalBytes.Length != replacementBytes.Length || offset < 0)
        {
            throw new InvalidOperationException("Mutation fixture cannot reauthenticate its bytes.");
        }

        replacementBytes.CopyTo(result.AsSpan(offset));
        return result;
    }
}
