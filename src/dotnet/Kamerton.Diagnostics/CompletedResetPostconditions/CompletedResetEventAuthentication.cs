using System.Collections.Generic;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.Diagnostics;
using Kamerton.Diagnostics.CompletedReset;
using static Kamerton.Diagnostics.CompletedReset.CompletedResetValidationPrimitives;

namespace Kamerton.Diagnostics.CompletedResetPostconditions;

internal static class CompletedResetEventAuthentication
{
    internal static void RequireBindings(CompletedResetValidationContext context)
    {
        NeuronCoordinate[] coordinates = CompletedResetEventBindings.RequireSelectionBindings(context);
        RequireLedgerAdvance(context, coordinates);
        RequireCohortBindings(context);
    }

    private static void RequireLedgerAdvance(
        CompletedResetValidationContext context,
        IReadOnlyList<NeuronCoordinate> coordinates
    )
    {
        SortedDictionary<NeuronCoordinate, int> expected = [];
        foreach (CompletedResetLedgerEntrySnapshot entry in context.Before.Ledger.Entries)
        {
            expected.Add(new NeuronCoordinate(entry.BlockNumber, entry.IntermediateIndex), entry.ResetGeneration);
        }

        foreach (NeuronCoordinate coordinate in coordinates)
        {
            int prior = expected.TryGetValue(coordinate, out int generation) ? generation : 0;
            if (prior == MaximumResetGeneration)
            {
                throw Failure(
                    CompletedResetValidationRule.LedgerAdvance,
                    "Reset generation cannot advance past the PRNG domain."
                );
            }

            expected[coordinate] = prior + 1;
        }

        if (context.After.Ledger.Entries.Count != expected.Count)
        {
            throw Failure(
                CompletedResetValidationRule.LedgerAdvance,
                "Post-reset generation ledger is not the exact selected advance."
            );
        }

        int index = 0;
        foreach (KeyValuePair<NeuronCoordinate, int> entry in expected)
        {
            CompletedResetLedgerEntrySnapshot actual = context.After.Ledger.Entries[index++];
            if (
                actual.BlockNumber != entry.Key.BlockNumber
                || actual.IntermediateIndex != entry.Key.IntermediateIndex
                || actual.ResetGeneration != entry.Value
            )
            {
                throw Failure(
                    CompletedResetValidationRule.LedgerAdvance,
                    "Post-reset generation ledger is not the exact selected advance."
                );
            }
        }
    }

    private static void RequireCohortBindings(CompletedResetValidationContext context)
    {
        Dictionary<NeuronCoordinate, int> generations = [];
        foreach (CompletedResetLedgerEntrySnapshot entry in context.After.Ledger.Entries)
        {
            generations.Add(new NeuronCoordinate(entry.BlockNumber, entry.IntermediateIndex), entry.ResetGeneration);
        }

        ModelConfiguration configuration = context.Configuration.ModelConfiguration;
        foreach (CompletedResetEventSliceSnapshot slice in context.ResetEvent.SelectedSlices)
        {
            ulong expectedOrdinal = IntermediateCohortOrdinal(
                configuration,
                slice.BlockNumber,
                slice.IntermediateIndex
            );
            if (
                slice.UpdateCohortOrdinal != expectedOrdinal
                || !generations.TryGetValue(
                    new NeuronCoordinate(slice.BlockNumber, slice.IntermediateIndex),
                    out int generation
                )
                || slice.ResetGeneration != generation
            )
            {
                throw Failure(
                    CompletedResetValidationRule.EventCohortBinding,
                    "Reset event slice does not bind its cohort or reset generation."
                );
            }
        }
    }
}
