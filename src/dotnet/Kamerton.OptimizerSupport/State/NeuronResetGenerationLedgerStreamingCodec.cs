using System;
using System.Collections.Generic;
using System.IO;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.State;

/// <summary>Family-shared semantic adapter over the shared streaming ledger grammar.</summary>
internal static class NeuronResetGenerationLedgerStreamingCodec<TPlan, TPolicy>
    where TPlan : class
    where TPolicy : struct, INeuronResetGenerationLedgerPolicy<TPlan>
{
    internal static ulong Measure(TPlan parameterPlan, NeuronResetGenerationLedger<TPlan, TPolicy> ledger)
    {
        ArgumentNullException.ThrowIfNull(ledger);
        ledger.Validate(parameterPlan);
        ulong byteCount = NeuronResetGenerationLedgerWireGrammar.EmptyLedgerByteCount;
        for (int entryIndex = 0; entryIndex < ledger.NeuronResetGenerationEntries.Count; entryIndex++)
        {
            NeuronResetGenerationEntry entry = ledger.NeuronResetGenerationEntries[entryIndex];
            byteCount = checked(
                byteCount
                + NeuronResetGenerationLedgerWireGrammar.MeasureEntry(
                    entry.BlockNumber,
                    entry.IntermediateIndex,
                    entry.NeuronResetGeneration,
                    entryIndex != 0
                )
            );
        }

        return byteCount;
    }

    internal static PayloadIdentity Write(
        TPlan parameterPlan,
        NeuronResetGenerationLedger<TPlan, TPolicy> ledger,
        Stream destination
    )
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (!destination.CanWrite)
        {
            throw new OptimizerException("Neuron reset ledger destination must be writable.");
        }

        ulong expectedByteCount = Measure(parameterPlan, ledger);
        using NeuronResetGenerationLedgerWireWriter writer = new(destination);
        writer.WriteHeader(ledger.InitializationEventIdentitySha256);
        foreach (NeuronResetGenerationEntry entry in ledger.NeuronResetGenerationEntries)
        {
            writer.WriteEntry(entry.BlockNumber, entry.IntermediateIndex, entry.NeuronResetGeneration);
        }

        PayloadIdentity identity = writer.Complete();
        if (identity.ByteCount != expectedByteCount)
        {
            throw new InvalidOperationException("Neuron reset ledger measurement and emission disagree.");
        }

        return identity;
    }

    internal static NeuronResetGenerationLedger<TPlan, TPolicy> Read(
        TPlan parameterPlan,
        Stream source,
        ulong expectedByteCount,
        string expectedSha256
    )
    {
        ArgumentNullException.ThrowIfNull(parameterPlan);
        NeuronBounds bounds = TPolicy.DescribeNeuronBounds(parameterPlan);
        ulong maximumByteCount = MaximumByteCount(bounds);
        if (expectedByteCount is 0 || expectedByteCount > maximumByteCount)
        {
            throw new OptimizerException("Neuron reset ledger exceeds its configuration-derived byte bound.");
        }

        using NeuronResetGenerationLedgerWireReader reader = new(source, expectedByteCount, expectedSha256);
        string initializationIdentity = reader.ReadInitializationEventIdentitySha256();
        List<NeuronResetGenerationEntry> entries = [];
        while (
            reader.TryReadEntry(
                bounds.BlockCount - 1,
                bounds.IntermediateWidth - 1,
                NeuronResetGenerationLedgerContract.MaximumGeneration,
                out NeuronResetGenerationLedgerWireEntry wireEntry
            )
        )
        {
            NeuronResetGenerationLedgerContract.RequireGeneration(wireEntry.NeuronResetGeneration);
            entries.Add(
                new NeuronResetGenerationEntry(
                    wireEntry.BlockNumber,
                    wireEntry.IntermediateIndex,
                    wireEntry.NeuronResetGeneration
                )
            );
            reader.CompleteEntry();
        }

        reader.Complete();
        NeuronResetGenerationLedger<TPlan, TPolicy> ledger = new(initializationIdentity, entries);
        ledger.Validate(parameterPlan);
        return ledger;
    }

    internal static ulong MaximumByteCount(TPlan parameterPlan)
    {
        return MaximumByteCount(TPolicy.DescribeNeuronBounds(parameterPlan));
    }

    private static ulong MaximumByteCount(NeuronBounds bounds)
    {
        return NeuronResetGenerationLedgerWireGrammar.MaximumByteCount(
            bounds.BlockCount,
            (ulong)bounds.IntermediateWidth,
            NeuronResetGenerationLedgerContract.MaximumGeneration
        );
    }
}
