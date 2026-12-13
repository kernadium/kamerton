using System;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer;

/// <summary>Immutable request-local bitmap of complete frozen update cohorts.</summary>
internal sealed class FreezeSelection : OptimizerFreezeSelection
{
    private const int CohortsPerWordShift = 6;
    private const int CohortsPerWord = 1 << CohortsPerWordShift;
    private readonly ulong cohortCount;
    private readonly ulong[] frozenCohortWords;

    private FreezeSelection(OptimizerCohortLayout cohortLayout, ulong[] frozenCohortWords, bool hasFrozenCohorts)
        : base(cohortLayout)
    {
        cohortCount = cohortLayout.CohortCount;
        this.frozenCohortWords = frozenCohortWords;
        HasFrozenCohorts = hasFrozenCohorts;
    }

    internal bool HasFrozenCohorts { get; }

    /// <summary>Captures one canonical sorted selection; an empty span keeps every cohort active.</summary>
    internal static FreezeSelection Create(
        OptimizerCohortLayout cohortLayout,
        ReadOnlySpan<string> updateCohortOrdinals
    )
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        if (cohortLayout.CohortCount == 0)
        {
            throw new OptimizerException("A freeze selection requires at least one update cohort.");
        }

        ulong wordCount = checked(
            (cohortLayout.CohortCount >> CohortsPerWordShift)
            + ((cohortLayout.CohortCount & (CohortsPerWord - 1)) == 0 ? 0UL : 1UL)
        );
        ulong[] words = OptimizerArrayAllocation.Allocate<ulong>(wordCount, "freeze selection bitmap");
        ReadValidatedOrdinals(cohortLayout, updateCohortOrdinals, (_, ordinal) =>
            words[checked((int)(ordinal >> CohortsPerWordShift))] |=
                1UL << checked((int)(ordinal & (CohortsPerWord - 1)))
        );
        return new FreezeSelection(cohortLayout, words, updateCohortOrdinals.Length != 0);
    }

    /// <summary>Returns whether the complete owning cohort is held unchanged in this apply.</summary>
    internal override bool IsFrozen(ulong updateCohortOrdinal)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(updateCohortOrdinal, cohortCount);
        return IsFrozenUnchecked(updateCohortOrdinal);
    }

    internal bool IsFrozenUnchecked(ulong updateCohortOrdinal)
    {
        ulong word = frozenCohortWords[checked((int)(updateCohortOrdinal >> CohortsPerWordShift))];
        ulong mask = 1UL << checked((int)(updateCohortOrdinal & (CohortsPerWord - 1)));
        return (word & mask) != 0;
    }
}
