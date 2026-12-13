using System;
using System.Globalization;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Dimensions describing an update cohort layout for freeze selection validation.</summary>
internal interface IOptimizerCohortDimensions
{
    int BlockCount { get; }
    ulong CohortCount { get; }
    ulong InputWidth { get; }
    ulong IntermediateWidth { get; }
    ulong ModelWidth { get; }
    ulong OutputWidth { get; }
}

/// <summary>Base validation and cohort layout bounds for request-local freeze selection.</summary>
internal abstract class OptimizerFreezeSelection
{
    private readonly int blockCount;
    private readonly ulong cohortCount;
    private readonly ulong inputWidth;
    private readonly ulong intermediateWidth;
    private readonly ulong modelWidth;
    private readonly ulong outputWidth;

    protected OptimizerFreezeSelection(IOptimizerCohortDimensions cohortLayout)
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        inputWidth = cohortLayout.InputWidth;
        modelWidth = cohortLayout.ModelWidth;
        intermediateWidth = cohortLayout.IntermediateWidth;
        blockCount = cohortLayout.BlockCount;
        outputWidth = cohortLayout.OutputWidth;
        cohortCount = cohortLayout.CohortCount;
    }

    /// <summary>Returns whether the complete owning cohort participates in this apply.</summary>
    internal bool IsActive(ulong updateCohortOrdinal) => !IsFrozen(updateCohortOrdinal);

    /// <summary>Returns whether the complete owning cohort is held unchanged in this apply.</summary>
    internal abstract bool IsFrozen(ulong updateCohortOrdinal);

    /// <summary>Refuses reuse against a graph with a different cohort denominator.</summary>
    internal void RequireLayout(IOptimizerCohortDimensions cohortLayout)
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        if (
            cohortLayout.InputWidth != inputWidth
            || cohortLayout.ModelWidth != modelWidth
            || cohortLayout.IntermediateWidth != intermediateWidth
            || cohortLayout.BlockCount != blockCount
            || cohortLayout.OutputWidth != outputWidth
            || cohortLayout.CohortCount != cohortCount
        )
        {
            throw new OptimizerException("Freeze selection layout does not match the parameter plan.");
        }
    }

    protected static void ReadValidatedOrdinals(
        IOptimizerCohortDimensions cohortLayout,
        ReadOnlySpan<string> updateCohortOrdinals,
        Action<int, ulong> acceptOrdinal
    )
    {
        ArgumentNullException.ThrowIfNull(cohortLayout);
        ArgumentNullException.ThrowIfNull(acceptOrdinal);
        if (cohortLayout.CohortCount == 0)
        {
            throw new OptimizerException("A freeze selection requires at least one update cohort.");
        }

        string maximumOrdinal = checked(cohortLayout.CohortCount - 1).ToString(CultureInfo.InvariantCulture);
        ulong priorOrdinal = 0;
        for (int selectionIndex = 0; selectionIndex < updateCohortOrdinals.Length; selectionIndex++)
        {
            string? candidateOrdinalText = updateCohortOrdinals[selectionIndex];
            RequireCanonicalOrdinalText(candidateOrdinalText);
            string ordinalText = candidateOrdinalText;
            RequireWithinCohortCount(ordinalText, maximumOrdinal);
            ulong ordinal = ulong.Parse(ordinalText, CultureInfo.InvariantCulture);
            if (selectionIndex > 0 && ordinal <= priorOrdinal)
            {
                throw new OptimizerException("Freeze cohort ordinals must be numerically sorted and unique.");
            }

            acceptOrdinal(selectionIndex, ordinal);
            priorOrdinal = ordinal;
        }
    }

    protected static void RequireCanonicalOrdinalText(string? ordinalText)
    {
        if (string.IsNullOrEmpty(ordinalText) || (ordinalText.Length > 1 && ordinalText[0] == '0'))
        {
            throw InvalidOrdinalGrammar();
        }

        foreach (char character in ordinalText)
        {
            if (character is < '0' or > '9')
            {
                throw InvalidOrdinalGrammar();
            }
        }
    }

    protected static void RequireWithinCohortCount(string ordinalText, string maximumOrdinal)
    {
        if (
            ordinalText.Length > maximumOrdinal.Length
            || (ordinalText.Length == maximumOrdinal.Length && string.CompareOrdinal(ordinalText, maximumOrdinal) > 0)
        )
        {
            throw new OptimizerException("Freeze cohort ordinal must be less than the cohort count.");
        }
    }

    private static OptimizerException InvalidOrdinalGrammar()
    {
        return new OptimizerException("Freeze cohort ordinals must be canonical unsigned-decimal strings.");
    }
}
