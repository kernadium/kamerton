using System.Runtime.CompilerServices;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer;

internal static class UpdateCohortAgeTransition
{
    /// <summary>Builds one private complete post-apply age candidate without mutating its source.</summary>
    internal static UpdateCohortAgeState Advance(
        OptimizerCohortLayout cohortLayout,
        OptimizerConfiguration optimizerConfiguration,
        UpdateCohortAgeState current,
        FreezeSelection freezeSelection
    )
    {
        (float[] nextFirstBetaProduct, float[] nextSecondBetaProduct) = UpdateCohortAgeState.AllocateAdvanceProducts(
            cohortLayout,
            optimizerConfiguration,
            current,
            freezeSelection
        );
        current.FirstBetaProduct.CopyTo(nextFirstBetaProduct);
        current.SecondBetaProduct.CopyTo(nextSecondBetaProduct);
        for (int cohortIndex = 0; cohortIndex < nextFirstBetaProduct.Length; cohortIndex++)
        {
            ulong cohortOrdinal = (ulong)cohortIndex;
            if (freezeSelection.HasFrozenCohorts && freezeSelection.IsFrozenUnchecked(cohortOrdinal))
            {
                continue;
            }

            nextFirstBetaProduct[cohortIndex] = MultiplyBinary32(
                current.FirstBetaProduct[cohortIndex],
                optimizerConfiguration.BetaOne
            );
            nextSecondBetaProduct[cohortIndex] = MultiplyBinary32(
                current.SecondBetaProduct[cohortIndex],
                optimizerConfiguration.BetaTwo
            );
        }

        return new UpdateCohortAgeState(nextFirstBetaProduct, nextSecondBetaProduct, checked(current.UpdateCount + 1));
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static float MultiplyBinary32(float product, float beta)
    {
        // Contract: active_product = R32(product * beta), OPT-AGE-001 product_update.
        // This explicit binary32 return enforces the R32 rounding boundary.
        return product * beta;
    }
}
