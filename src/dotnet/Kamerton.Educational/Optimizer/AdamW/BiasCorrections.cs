using System;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.AdamW;

/// <summary>One step's active-cohort constants; default slots for frozen cohorts are never consumed.</summary>
internal sealed class BiasCorrections
{
    private readonly BiasCorrection[] values;

    private BiasCorrections(BiasCorrection[] values)
    {
        this.values = values;
    }

    internal BiasCorrection this[int cohortIndex] => values[cohortIndex];

    internal static BiasCorrections ForActiveCohorts(
        UpdateCohortAgeState ages,
        FreezeSelection selection,
        Func<ulong, bool>? requiresCorrection = null
    )
    {
        BiasCorrection[] values = OptimizerArrayAllocation.Allocate<BiasCorrection>(
            (ulong)ages.FirstBetaProduct.Length,
            "active bias corrections"
        );
        for (int cohortIndex = 0; cohortIndex < values.Length; cohortIndex++)
        {
            if (
                selection.IsActive((ulong)cohortIndex)
                && (requiresCorrection is null || requiresCorrection((ulong)cohortIndex))
            )
            {
                values[cohortIndex] = AdamWUpdateLaw.CorrectionFor(
                    ages.FirstBetaProduct[cohortIndex],
                    ages.SecondBetaProduct[cohortIndex]
                );
            }
        }
        return new BiasCorrections(values);
    }
}
