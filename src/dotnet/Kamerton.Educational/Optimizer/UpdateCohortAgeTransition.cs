using Kamerton.Contracts.V1.Configuration;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer;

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
        for (int cohortIndex = 0; cohortIndex < nextFirstBetaProduct.Length; cohortIndex++)
        {
            ulong cohortOrdinal = (ulong)cohortIndex;
            bool active = freezeSelection.IsActive(cohortOrdinal);
            nextFirstBetaProduct[cohortIndex] = active
                ? MultiplyBinary32(current.FirstBetaProduct[cohortIndex], optimizerConfiguration.BetaOne)
                : current.FirstBetaProduct[cohortIndex];
            nextSecondBetaProduct[cohortIndex] = active
                ? MultiplyBinary32(current.SecondBetaProduct[cohortIndex], optimizerConfiguration.BetaTwo)
                : current.SecondBetaProduct[cohortIndex];
        }

        return new UpdateCohortAgeState(nextFirstBetaProduct, nextSecondBetaProduct, checked(current.UpdateCount + 1));
    }

    private static float MultiplyBinary32(float product, float beta)
    {
        // Contract: active_product = R32(product * beta), OPT-AGE-001 product_update.
        // This explicit binary32 return is the educational route's R32 boundary.
        return product * beta;
    }
}
