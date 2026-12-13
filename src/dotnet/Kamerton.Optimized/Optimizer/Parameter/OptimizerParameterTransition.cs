using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.Optimized.Optimizer.Cohort;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.Optimized.Optimizer.State;
using Kamerton.OptimizerSupport;
using Kamerton.OptimizerSupport.Inventory;

namespace Kamerton.Optimized.Optimizer.Parameter;

/// <summary>Streams one complete optimizer payload and private parameter candidate.</summary>
internal static class OptimizerParameterTransition
{
    internal const int BlockElementCount = OptimizerBinary32ParameterTransition.BlockElementCount;

    internal static OptimizerStatePayload Apply(
        ParameterShapePlan parameterPlan,
        OptimizerCohortLayout cohortLayout,
        OptimizerConfiguration configuration,
        OptimizerParameterInventory parameters,
        OptimizerGradientInventory gradients,
        OptimizerState currentState,
        UpdateCohortAgeState nextAges,
        FreezeSelection freezeSelection,
        IOptimizerParameterUpdateTransaction transaction,
        int workerCount
    )
    {
        OptimizerParameterMomentState[] entries = OptimizerArrayAllocation.Allocate<OptimizerParameterMomentState>(
            (ulong)parameterPlan.Count,
            "optimizer-step state candidate"
        );
        // One buffer for every q8 parameter of the step: each is finished and written before the next begins.
        ulong largestParameter = 0;
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            largestParameter = Math.Max(largestParameter, parameterPlan[parameterIndex].Shape.ElementCount);
        }

        float[] candidateScratch = OptimizerArrayAllocation.AllocateUninitialized<float>(
            largestParameter,
            "optimizer-step parameter candidate scratch"
        );
        AdamWCohortUpdatePlan? uniformActiveCohortPlan = TryBindUniformActiveCohortPlan(nextAges, freezeSelection);
        for (int parameterIndex = 0; parameterIndex < parameterPlan.Count; parameterIndex++)
        {
            OptimizerParameterUpdateContext context = new(
                parameterIndex,
                parameterPlan[parameterIndex],
                cohortLayout,
                configuration,
                parameters,
                gradients,
                nextAges,
                freezeSelection,
                transaction,
                candidateScratch,
                workerCount,
                uniformActiveCohortPlan
            );
            entries[parameterIndex] = ApplyParameter(context, currentState.Payload[parameterIndex]);
        }

        return OptimizerStatePolicy.CreatePayload(parameterPlan, configuration.OptimizerVariant, entries);
    }

    private static AdamWCohortUpdatePlan? TryBindUniformActiveCohortPlan(
        UpdateCohortAgeState nextAges,
        FreezeSelection freezeSelection
    )
    {
        if (freezeSelection.HasFrozenCohorts)
        {
            return null;
        }

        ReadOnlySpan<float> firstProducts = nextAges.FirstBetaProduct;
        ReadOnlySpan<float> secondProducts = nextAges.SecondBetaProduct;
        if (firstProducts.IsEmpty || secondProducts.Length != firstProducts.Length)
        {
            return null;
        }

        float first0 = firstProducts[0];
        float second0 = secondProducts[0];
        if (!IsValidUniformBetaProduct(first0) || !IsValidUniformBetaProduct(second0))
        {
            return null;
        }

        uint first0Bits = BitConverter.SingleToUInt32Bits(first0);
        uint second0Bits = BitConverter.SingleToUInt32Bits(second0);
        for (int index = 1; index < firstProducts.Length; index++)
        {
            if (
                BitConverter.SingleToUInt32Bits(firstProducts[index]) != first0Bits
                || BitConverter.SingleToUInt32Bits(secondProducts[index]) != second0Bits
            )
            {
                return null;
            }
        }

        return AdamWUpdateLaw.BindCohort(first0, second0);
    }

    private static bool IsValidUniformBetaProduct(float value)
    {
        return float.IsFinite(value)
            && value >= 0.0F
            && value < 1.0F
            && BitConverter.SingleToInt32Bits(value) != int.MinValue
            && (1.0F - value) > 0.0F;
    }

    private static OptimizerParameterMomentState ApplyParameter(
        OptimizerParameterUpdateContext context,
        OptimizerParameterMomentState currentEntry
    )
    {
        return (currentEntry.FirstMoment, currentEntry.SecondMoment) switch
        {
            (Binary32MomentStorage first, Binary32MomentStorage second) =>
                OptimizerBinary32ParameterTransition.ApplyBinary32(context, first, second),
            (BlockwiseQ8MomentStorage first, BlockwiseQ8MomentStorage second) => OptimizerQ8ParameterTransition.Apply(
                context,
                first,
                second
            ),
            _ => throw new OptimizerException("Optimizer-state moment pair has incompatible storage representations."),
        };
    }
}
