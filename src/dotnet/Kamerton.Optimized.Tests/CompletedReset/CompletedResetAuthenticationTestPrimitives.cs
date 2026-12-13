using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal static class CompletedResetAuthenticationTestPrimitives
{
    internal static CompletedResetLedgerSnapshot ReencodeLedger(
        ParameterShapePlan plan,
        CompletedResetLedgerSnapshot source,
        IReadOnlyList<CompletedResetLedgerEntrySnapshot> entries
    )
    {
        NeuronResetGenerationEntry[] authenticatedEntries = new NeuronResetGenerationEntry[entries.Count];
        for (int index = 0; index < authenticatedEntries.Length; index++)
        {
            CompletedResetLedgerEntrySnapshot entry = entries[index];
            authenticatedEntries[index] = new NeuronResetGenerationEntry(
                entry.BlockNumber,
                entry.IntermediateIndex,
                entry.ResetGeneration
            );
        }

        NeuronResetGenerationLedger ledger = new(source.InitializationIdentitySha256, authenticatedEntries);
        byte[] payload = NeuronResetGenerationLedgerCodec.Encode(plan, ledger);
        return new CompletedResetLedgerSnapshot(
            source.InitializationIdentitySha256,
            entries,
            payload,
            NeuronResetGenerationLedgerCodec.Hash(payload)
        );
    }
}
