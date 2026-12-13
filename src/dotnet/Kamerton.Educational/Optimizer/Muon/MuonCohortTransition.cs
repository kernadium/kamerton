using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Muon;

/// <summary>OPT-AGE-0012 keeps Muon cohort products at positive one; only the remainder ages.</summary>
internal static class MuonCohortTransition
{
    internal static bool IsMuonCohort(OptimizerCohortLayout layout, ulong ordinal)
    {
        if (ordinal < layout.ModelWidth)
        {
            return false;
        }
        ulong withinBlocks = ordinal - layout.ModelWidth;
        ulong stride = checked(layout.ModelWidth + layout.IntermediateWidth);
        return withinBlocks < checked((ulong)layout.BlockCount * stride) && withinBlocks % stride >= layout.ModelWidth;
    }

    internal static void RequireMuonProducts(OptimizerCohortLayout layout, UpdateCohortAgeState ages)
    {
        for (int index = 0; index < ages.FirstBetaProduct.Length; index++)
        {
            if (
                IsMuonCohort(layout, (ulong)index)
                && (
                    BitConverter.SingleToInt32Bits(ages.FirstBetaProduct[index]) != 0x3f800000
                    || BitConverter.SingleToInt32Bits(ages.SecondBetaProduct[index]) != 0x3f800000
                )
            )
            {
                throw new OptimizerException("Muon-owned cohort beta products must remain exact positive one.");
            }
        }
    }

    internal static UpdateCohortAgeState Advance(
        OptimizerCohortLayout layout,
        OptimizerConfiguration configuration,
        UpdateCohortAgeState current,
        FreezeSelection freeze
    )
    {
        freeze.RequireLayout(layout);
        RequireMuonProducts(layout, current);
        if (current.UpdateCount == ulong.MaxValue)
        {
            throw new OptimizerException("Update-count overflow would exceed uint64.");
        }
        float[] first = current.FirstBetaProduct.ToArray();
        float[] second = current.SecondBetaProduct.ToArray();
        for (int index = 0; index < first.Length; index++)
        {
            if (freeze.IsActive((ulong)index) && !IsMuonCohort(layout, (ulong)index))
            {
                first[index] = Binary32Arithmetic.Multiply(
                    first[index],
                    configuration.BetaOne,
                    "Muon remainder first-beta product"
                );
                second[index] = Binary32Arithmetic.Multiply(
                    second[index],
                    configuration.BetaTwo,
                    "Muon remainder second-beta product"
                );
            }
        }
        return UpdateCohortAgeState.CreateAuthenticated(
            layout.CohortCount,
            first,
            second,
            checked(current.UpdateCount + 1)
        );
    }
}
