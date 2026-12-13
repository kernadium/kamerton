using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Family-shared semantic adapter over the shared canonical ledger wire codec.</summary>
internal static class NeuronResetGenerationLedgerCodec<TPlan, TPolicy>
    where TPlan : class
    where TPolicy : struct, INeuronResetGenerationLedgerPolicy<TPlan>
{
    internal const int TinyAdapterMaximumByteCount = NeuronResetGenerationLedgerWireCodec.TinyAdapterMaximumByteCount;

    internal static byte[] Encode(TPlan parameterPlan, NeuronResetGenerationLedger<TPlan, TPolicy> ledger)
    {
        ArgumentNullException.ThrowIfNull(ledger);
        ledger.Validate(parameterPlan);
        if (
            NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>.Measure(parameterPlan, ledger)
            > TinyAdapterMaximumByteCount
        )
        {
            throw new OptimizerException(
                "Neuron reset ledger whole-byte adapter is limited to small artifacts; use streaming."
            );
        }

        NeuronResetGenerationLedgerWireEntry[] wireEntries = new NeuronResetGenerationLedgerWireEntry[
            ledger.NeuronResetGenerationEntries.Count
        ];
        for (int entryIndex = 0; entryIndex < wireEntries.Length; entryIndex++)
        {
            NeuronResetGenerationEntry entry = ledger.NeuronResetGenerationEntries[entryIndex];
            wireEntries[entryIndex] = new NeuronResetGenerationLedgerWireEntry(
                entry.BlockNumber,
                entry.IntermediateIndex,
                entry.NeuronResetGeneration
            );
        }

        return NeuronResetGenerationLedgerWireCodec.Encode(ledger.InitializationEventIdentitySha256, wireEntries);
    }

    internal static NeuronResetGenerationLedger<TPlan, TPolicy> Decode(TPlan parameterPlan, ReadOnlySpan<byte> payload)
    {
        using NeuronResetGenerationLedgerWireDocumentReader reader = NeuronResetGenerationLedgerWireDocumentReader.Open(
            payload
        );
        string initializationIdentity = NeuronResetGenerationLedgerContract.RequireInitializationIdentity(
            reader.ReadInitializationEventIdentitySha256()
        );
        NeuronResetGenerationEntry[] entries = new NeuronResetGenerationEntry[reader.EntryCount];
        for (int entryIndex = 0; entryIndex < entries.Length; entryIndex++)
        {
            NeuronResetGenerationLedgerWireEntry wireEntry = reader.ReadEntry(entryIndex);
            NeuronResetGenerationLedgerContract.RequireGeneration(wireEntry.NeuronResetGeneration);
            entries[entryIndex] = new NeuronResetGenerationEntry(
                wireEntry.BlockNumber,
                wireEntry.IntermediateIndex,
                wireEntry.NeuronResetGeneration
            );
        }

        NeuronResetGenerationLedger<TPlan, TPolicy> ledger = new(initializationIdentity, entries);
        ledger.Validate(parameterPlan);
        if (!payload.SequenceEqual(Encode(parameterPlan, ledger)))
        {
            throw new OptimizerException("Neuron reset ledger bytes are not canonical v1 JSON.");
        }

        return ledger;
    }

    internal static string Hash(ReadOnlySpan<byte> payload)
    {
        return NeuronResetGenerationLedgerWireCodec.Hash(payload);
    }
}
