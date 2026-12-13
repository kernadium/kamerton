using System;
using System.Diagnostics;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport.Inventory;

/// <summary>One tensor's admitted element-to-age mapping; only integer addressing lives here.</summary>
/// <remarks>The configured optimizer builds these once, not while updating each weight.</remarks>
[DebuggerDisplay("{Description,nq}, {ElementCount} elements")]
internal closed class UpdateCohortMap(ulong elementCount)
{
    internal ulong ElementCount { get; } = elementCount;
    internal abstract string Description { get; }

    internal ulong GetOrdinal(ulong elementNumber)
    {
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(elementNumber, ElementCount);
        try
        {
            return Map(elementNumber);
        }
        catch (OverflowException error)
        {
            throw new OptimizerException("Update-cohort ordinal overflows uint64.", error);
        }
    }

    private protected abstract ulong Map(ulong elementNumber);

    internal sealed class Consecutive(ulong elementCount, ulong cohortBase) : UpdateCohortMap(elementCount)
    {
        private readonly ulong cohortBase = cohortBase;
        internal override string Description => "one element per cohort";

        private protected override ulong Map(ulong elementNumber)
        {
            return checked(cohortBase + elementNumber);
        }
    }

    internal sealed class Rows(ulong elementCount, ulong cohortBase, ulong rowWidth) : UpdateCohortMap(elementCount)
    {
        private readonly ulong cohortBase = cohortBase;
        private readonly ulong rowWidth = rowWidth;
        internal override string Description => "one row per cohort";

        private protected override ulong Map(ulong elementNumber)
        {
            return checked(cohortBase + (elementNumber / rowWidth));
        }
    }

    internal sealed class Columns(ulong elementCount, ulong cohortBase, ulong rowWidth) : UpdateCohortMap(elementCount)
    {
        private readonly ulong cohortBase = cohortBase;
        private readonly ulong rowWidth = rowWidth;
        internal override string Description => "one column per cohort";

        private protected override ulong Map(ulong elementNumber)
        {
            return checked(cohortBase + (elementNumber % rowWidth));
        }
    }
}
