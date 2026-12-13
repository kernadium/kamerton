using System;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Kamerton.Optimized.Optimizer.Q8;

namespace Kamerton.Optimized.Optimizer;

/// <summary>Executes 512-bit noncontracting binary32 RNE AdamW block updates with scalar fault replay.</summary>
internal static class AdamWVector512Update
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static int Apply(
        AdamWParameterUpdatePlan parameterPlan,
        AdamWCohortUpdatePlan cohortPlan,
        Span<float> masterParameters,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoments,
        Span<float> secondMoments
    )
    {
        int width = Vector512<float>.Count;
        int limit = masterParameters.Length - width;
        Plan512 plan = new(parameterPlan, cohortPlan);
        Vector512<uint> magnitudeMask = Vector512.Create(OptimizerQ8Binary32Arithmetic.MagnitudeMask);
        Vector512<uint> exponentMask = Vector512.Create(OptimizerQ8Binary32Arithmetic.ExponentMask);
        ref float paramRef = ref MemoryMarshal.GetReference(masterParameters);
        ref float gradRef = ref MemoryMarshal.GetReference(gradients);
        ref float firstRef = ref MemoryMarshal.GetReference(firstMoments);
        ref float secondRef = ref MemoryMarshal.GetReference(secondMoments);

        int index = 0;
        for (; index <= limit; index += width)
        {
            if (
                !TryApplySlice(
                    in plan,
                    magnitudeMask,
                    exponentMask,
                    ref paramRef,
                    ref gradRef,
                    ref firstRef,
                    ref secondRef,
                    (nuint)index
                )
            )
            {
                AdamWUpdateLaw.ApplyScalarRange(
                    parameterPlan,
                    cohortPlan,
                    masterParameters.Slice(index, width),
                    gradients.Slice(index, width),
                    firstMoments.Slice(index, width),
                    secondMoments.Slice(index, width)
                );
            }
        }

        return index;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryApplySlice(
        in Plan512 plan,
        Vector512<uint> magnitudeMask,
        Vector512<uint> exponentMask,
        ref float paramRef,
        ref float gradRef,
        ref float firstRef,
        ref float secondRef,
        nuint offset
    )
    {
        Vector512<float> theta = Vector512.LoadUnsafe(ref paramRef, offset);
        Vector512<float> grad = Vector512.LoadUnsafe(ref gradRef, offset);
        Vector512<float> mPrev = Vector512.LoadUnsafe(ref firstRef, offset);
        Vector512<float> vPrev = Vector512.LoadUnsafe(ref secondRef, offset);

        // Execute the exact 15 noncontracting IEEE 754 binary32 RNE operations in scalar order.
        Vector512<float> mDecay = plan.BetaOne * mPrev;
        Vector512<float> mInnov = plan.OneMinusBetaOne * grad;
        Vector512<float> mNext = mDecay + mInnov;

        Vector512<float> gradSq = grad * grad;
        Vector512<float> vDecay = plan.BetaTwo * vPrev;
        Vector512<float> vInnov = plan.OneMinusBetaTwo * gradSq;
        Vector512<float> vNext = vDecay + vInnov;

        Vector512<float> mHat = mNext / plan.FirstCorrection;
        Vector512<float> vHat = vNext / plan.SecondCorrection;
        Vector512<float> vRoot = Vector512.Sqrt(vHat);
        Vector512<float> denom = vRoot + plan.OptimizerEpsilon;
        Vector512<float> direction = mHat / denom;

        Vector512<float> decayed = theta * plan.DecayMultiplier;
        Vector512<float> delta = plan.LearningRate * direction;
        Vector512<float> thetaNext = decayed - delta;

        // Track every input and every intermediate so no NaN or infinity can be masked by a later step.
        Vector512<uint> peak = TrackFour(Vector512<uint>.Zero, theta, grad, mPrev, vPrev, magnitudeMask);
        peak = TrackFour(peak, mDecay, mInnov, mNext, gradSq, magnitudeMask);
        peak = TrackFour(peak, vDecay, vInnov, vNext, mHat, magnitudeMask);
        peak = TrackFour(peak, vHat, vRoot, denom, direction, magnitudeMask);
        peak = TrackFour(peak, decayed, delta, thetaNext, thetaNext, magnitudeMask);

        if (Vector512.GreaterThanOrEqualAny(peak, exponentMask) || Vector512.LessThanAny(vPrev, Vector512<float>.Zero))
        {
            return false;
        }

        thetaNext.StoreUnsafe(ref paramRef, offset);
        mNext.StoreUnsafe(ref firstRef, offset);
        vNext.StoreUnsafe(ref secondRef, offset);
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<uint> TrackFour(
        Vector512<uint> current,
        Vector512<float> first,
        Vector512<float> second,
        Vector512<float> third,
        Vector512<float> fourth,
        Vector512<uint> mask
    )
    {
        Vector512<uint> pairA = Vector512.Max(first.AsUInt32() & mask, second.AsUInt32() & mask);
        Vector512<uint> pairB = Vector512.Max(third.AsUInt32() & mask, fourth.AsUInt32() & mask);
        return Vector512.Max(current, Vector512.Max(pairA, pairB));
    }

    private readonly struct Plan512(AdamWParameterUpdatePlan parameterPlan, AdamWCohortUpdatePlan cohortPlan)
    {
        internal readonly Vector512<float> BetaOne = Vector512.Create(parameterPlan.BetaOne);
        internal readonly Vector512<float> BetaTwo = Vector512.Create(parameterPlan.BetaTwo);
        internal readonly Vector512<float> OneMinusBetaOne = Vector512.Create(parameterPlan.OneMinusBetaOne);
        internal readonly Vector512<float> OneMinusBetaTwo = Vector512.Create(parameterPlan.OneMinusBetaTwo);
        internal readonly Vector512<float> LearningRate = Vector512.Create(parameterPlan.LearningRate);
        internal readonly Vector512<float> OptimizerEpsilon = Vector512.Create(parameterPlan.OptimizerEpsilon);
        internal readonly Vector512<float> DecayMultiplier = Vector512.Create(parameterPlan.DecayMultiplier);
        internal readonly Vector512<float> FirstCorrection = Vector512.Create(cohortPlan.FirstCorrection);
        internal readonly Vector512<float> SecondCorrection = Vector512.Create(cohortPlan.SecondCorrection);
    }
}
