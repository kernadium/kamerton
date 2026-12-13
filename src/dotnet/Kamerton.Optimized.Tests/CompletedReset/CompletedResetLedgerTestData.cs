using System;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Optimized.Tests.CompletedReset.CompletedResetAuthenticationTestPrimitives;
using static Kamerton.TestSupport.CompletedReset.CompletedResetTestMutations;

namespace Kamerton.Optimized.Tests.CompletedReset;

internal static class CompletedResetLedgerTestData
{
    internal static CompletedResetValidationRequest CreateRequest(string mutation)
    {
        CompletedResetValidationRequest valid = CompletedResetValidationTestContext.CreateHybridTwoBlock().Request;
        CompletedResetStateSnapshot before = valid.Before.CaptureAuthenticated();
        CompletedResetStateSnapshot after = valid.After.CaptureAuthenticated();
        ParameterShapePlan plan = ParameterShapePlan.Create(valid.Configuration.ModelConfiguration);
        return mutation switch
        {
            "prior-only-post" => MutatePost(plan, valid, before, after, 1, 3, 2),
            "new-post-generation" => MutatePost(plan, valid, before, after, 1, 2, 2),
            "existing-post-not-advanced" => MutatePost(plan, valid, before, after, 0, 1, 2),
            "pre-generation-ceiling" => MutatePre(plan, valid, before, after, 0, 1, 30_023_997),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
    }

    private static CompletedResetValidationRequest MutatePost(
        ParameterShapePlan plan,
        CompletedResetValidationRequest valid,
        CompletedResetStateSnapshot before,
        CompletedResetStateSnapshot after,
        int blockNumber,
        int intermediateIndex,
        int generation
    )
    {
        CompletedResetLedgerEntrySnapshot[] entries = Copy(after.Ledger.Entries);
        ReplaceGeneration(entries, blockNumber, intermediateIndex, generation);
        CompletedResetLedgerSnapshot ledger = ReencodeLedger(plan, after.Ledger, entries);
        CompletedResetEventSnapshot resetEvent = ReauthenticateEvent(
            after.LastResetEvent!,
            postLedgerSha256: ledger.PayloadSha256
        );
        CompletedResetStateSnapshot mutatedAfter = Replace(after, ledger: ledger, resetEvent: resetEvent);
        return valid with
        {
            Before = new FixedCompletedResetSnapshotSource(before),
            After = new FixedCompletedResetSnapshotSource(mutatedAfter),
        };
    }

    private static CompletedResetValidationRequest MutatePre(
        ParameterShapePlan plan,
        CompletedResetValidationRequest valid,
        CompletedResetStateSnapshot before,
        CompletedResetStateSnapshot after,
        int blockNumber,
        int intermediateIndex,
        int generation
    )
    {
        CompletedResetLedgerEntrySnapshot[] entries = Copy(before.Ledger.Entries);
        ReplaceGeneration(entries, blockNumber, intermediateIndex, generation);
        CompletedResetLedgerSnapshot ledger = ReencodeLedger(plan, before.Ledger, entries);
        CompletedResetEventSnapshot resetEvent = ReauthenticateEvent(
            after.LastResetEvent!,
            preLedgerSha256: ledger.PayloadSha256
        );
        CompletedResetStateSnapshot mutatedBefore = Replace(before, ledger: ledger);
        CompletedResetStateSnapshot mutatedAfter = Replace(after, resetEvent: resetEvent);
        return valid with
        {
            Before = new FixedCompletedResetSnapshotSource(mutatedBefore),
            After = new FixedCompletedResetSnapshotSource(mutatedAfter),
        };
    }

    private static void ReplaceGeneration(
        CompletedResetLedgerEntrySnapshot[] entries,
        int blockNumber,
        int intermediateIndex,
        int generation
    )
    {
        for (int index = 0; index < entries.Length; index++)
        {
            CompletedResetLedgerEntrySnapshot entry = entries[index];
            if (entry.BlockNumber == blockNumber && entry.IntermediateIndex == intermediateIndex)
            {
                entries[index] = entry with { ResetGeneration = generation };
                return;
            }
        }

        throw new InvalidOperationException("Ledger mutation coordinate was not found.");
    }
}
