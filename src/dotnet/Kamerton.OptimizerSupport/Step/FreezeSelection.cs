using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Step;

/// <summary>Immutable request-local selection of complete frozen update cohorts.</summary>
internal sealed class FreezeSelection : OptimizerFreezeSelection
{
    private readonly ulong cohortCount;
    private readonly ulong[] frozenCohortOrdinals;

    internal ReadOnlySpan<ulong> FrozenCohortOrdinals => frozenCohortOrdinals;

    private FreezeSelection(IOptimizerCohortDimensions cohortLayout, ulong[] frozenCohortOrdinals)
        : base(cohortLayout)
    {
        cohortCount = cohortLayout.CohortCount;
        this.frozenCohortOrdinals = frozenCohortOrdinals;
    }

    /// <summary>Captures one canonical sorted selection; an empty span keeps every cohort active.</summary>
    internal static FreezeSelection Create(
        IOptimizerCohortDimensions cohortLayout,
        ReadOnlySpan<string> updateCohortOrdinals
    )
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        if (cohortLayout.CohortCount == 0)
        {
            throw new OptimizerException("A freeze selection requires at least one update cohort.");
        }

        ulong[] decodedOrdinals = OptimizerArrayAllocation.Allocate<ulong>(
            (ulong)updateCohortOrdinals.Length,
            "freeze selection"
        );
        ReadValidatedOrdinals(cohortLayout, updateCohortOrdinals, (selectionIndex, ordinal) =>
            decodedOrdinals[selectionIndex] = ordinal
        );
        return new FreezeSelection(cohortLayout, decodedOrdinals);
    }

    /// <summary>Returns whether the complete owning cohort is held unchanged in this apply.</summary>
    internal override bool IsFrozen(ulong updateCohortOrdinal)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(updateCohortOrdinal, cohortCount);
        return Array.BinarySearch(frozenCohortOrdinals, updateCohortOrdinal) >= 0;
    }
}
