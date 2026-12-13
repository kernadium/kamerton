using System.Collections.Generic;
using Kamerton.Contracts.V1.Diagnostics;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics;

internal static class CompletedResetCohortPostconditions
{
    internal static void Require(CompletedResetValidationContext context)
    {
        IReadOnlyList<int> beforeFirst = context.Before.Cohorts.FirstBetaProduct.Bits;
        IReadOnlyList<int> beforeSecond = context.Before.Cohorts.SecondBetaProduct.Bits;
        IReadOnlyList<int> afterFirst = context.After.Cohorts.FirstBetaProduct.Bits;
        IReadOnlyList<int> afterSecond = context.After.Cohorts.SecondBetaProduct.Bits;
        if (
            beforeFirst.Count != afterFirst.Count
            || beforeSecond.Count != afterSecond.Count
            || context.Before.Cohorts.UpdateCount != context.After.Cohorts.UpdateCount
        )
        {
            throw Failure(
                CompletedResetValidationRule.CohortInventory,
                "Reset changed the cohort inventory or independent update receipt."
            );
        }

        HashSet<ulong> selectedOrdinals = [];
        foreach (CompletedResetEventSliceSnapshot slice in context.ResetEvent.SelectedSlices)
        {
            selectedOrdinals.Add(slice.UpdateCohortOrdinal);
        }

        int oneBits = System.BitConverter.SingleToInt32Bits(1.0F);
        for (int index = 0; index < afterFirst.Count; index++)
        {
            bool selected = selectedOrdinals.Contains(checked((ulong)index));
            int expectedFirst = selected ? oneBits : beforeFirst[index];
            int expectedSecond = selected ? oneBits : beforeSecond[index];
            if (afterFirst[index] != expectedFirst || afterSecond[index] != expectedSecond)
            {
                throw Failure(
                    CompletedResetValidationRule.CohortValues,
                    "Selected cohort products were not reset to one or untouched cohorts were re-aged."
                );
            }
        }
    }
}
