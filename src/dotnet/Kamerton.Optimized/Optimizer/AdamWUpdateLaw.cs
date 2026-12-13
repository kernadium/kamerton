using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.DataTypes;
using Kamerton.Optimized.Optimizer.Q8;
using Kamerton.OptimizerSupport;
using static Kamerton.DataTypes.Binary32Arithmetic;

namespace Kamerton.Optimized.Optimizer;

/// <summary>One storage-neutral AdamW element candidate.</summary>
internal readonly record struct AdamWElementUpdate(float MasterParameter, float FirstMoment, float SecondMoment);

/// <summary>Parameter-invariant binary32 scalars compiled once before a hot update loop.</summary>
internal readonly record struct AdamWParameterUpdatePlan(
    float BetaOne,
    float BetaTwo,
    float OneMinusBetaOne,
    float OneMinusBetaTwo,
    float LearningRate,
    float OptimizerEpsilon,
    float DecayMultiplier
);

/// <summary>Cohort-invariant bias corrections compiled once for a contiguous cohort run.</summary>
internal readonly record struct AdamWCohortUpdatePlan(float FirstCorrection, float SecondCorrection);

/// <summary>Applies decay-first AdamW through explicit, noncontracting binary32 microsites.</summary>
internal static class AdamWUpdateLaw
{
    internal static AdamWParameterUpdatePlan CreateParameterPlan(
        OptimizerConfiguration optimizerConfiguration,
        ParameterShapeDescriptor descriptor
    )
    {
        ArgumentNullException.ThrowIfNull(optimizerConfiguration);
        ArgumentNullException.ThrowIfNull(descriptor);

        float oneMinusBetaOne = Subtract(1.0F, optimizerConfiguration.BetaOne, "one minus beta_one");
        float oneMinusBetaTwo = Subtract(1.0F, optimizerConfiguration.BetaTwo, "one minus beta_two");
        float decayFraction = Multiply(
            optimizerConfiguration.LearningRate,
            optimizerConfiguration.WeightDecay,
            "decay fraction"
        );
        float decayMultiplier = OptimizerParameterSemantics.UsesWeightDecay(descriptor)
            ? Subtract(1.0F, decayFraction, "decay multiplier")
            : 1.0F;
        return new AdamWParameterUpdatePlan(
            optimizerConfiguration.BetaOne,
            optimizerConfiguration.BetaTwo,
            oneMinusBetaOne,
            oneMinusBetaTwo,
            optimizerConfiguration.LearningRate,
            optimizerConfiguration.OptimizerEpsilon,
            decayMultiplier
        );
    }

    internal static AdamWCohortUpdatePlan BindCohort(float nextFirstBetaProduct, float nextSecondBetaProduct)
    {
        OptimizerMomentStateAdmission.RequireAdvancedBetaProduct(nextFirstBetaProduct, "first-beta product");
        OptimizerMomentStateAdmission.RequireAdvancedBetaProduct(nextSecondBetaProduct, "second-beta product");
        float firstCorrection = Subtract(1.0F, nextFirstBetaProduct, "first bias correction");
        float secondCorrection = Subtract(1.0F, nextSecondBetaProduct, "second bias correction");
        if (!(firstCorrection > 0.0F && secondCorrection > 0.0F))
        {
            throw new OptimizerException("Active cohort bias corrections must be positive.");
        }

        return new AdamWCohortUpdatePlan(firstCorrection, secondCorrection);
    }

    internal static AdamWElementUpdate Apply(
        AdamWParameterUpdatePlan parameterPlan,
        AdamWCohortUpdatePlan cohortPlan,
        float masterParameter,
        float gradient,
        float firstMoment,
        float secondMoment
    )
    {
        DataTypeOperations.ValidateFinite(masterParameter, "master parameter");
        DataTypeOperations.ValidateFinite(gradient, "gradient");
        DataTypeOperations.ValidateFinite(firstMoment, "first moment");
        DataTypeOperations.ValidateFinite(secondMoment, "second moment");
        if (secondMoment < 0.0F)
        {
            throw new OptimizerException("Second moment must be nonnegative.");
        }

        // m' = beta1*m + (1-beta1)*g; v' = beta2*v + (1-beta2)*(g*g).
        // Preserve each checked R32 microsite rather than reassociating this equation.
        float firstDecay = Multiply(parameterPlan.BetaOne, firstMoment, "first moment decay");
        float firstInnovation = Multiply(parameterPlan.OneMinusBetaOne, gradient, "first moment innovation");
        float nextFirstMoment = Add(firstDecay, firstInnovation, "first moment");

        float gradientSquare = Multiply(gradient, gradient, "gradient square");
        float secondDecay = Multiply(parameterPlan.BetaTwo, secondMoment, "second moment decay");
        float secondInnovation = Multiply(parameterPlan.OneMinusBetaTwo, gradientSquare, "second moment innovation");
        float nextSecondMoment = Add(secondDecay, secondInnovation, "second moment");

        // m_hat = m'/(1-product(beta1)); v_hat = v'/(1-product(beta2)).
        float correctedFirst = Divide(nextFirstMoment, cohortPlan.FirstCorrection, "corrected first moment");
        float correctedSecond = Divide(nextSecondMoment, cohortPlan.SecondCorrection, "corrected second moment");
        float secondMomentRoot = SquareRoot(correctedSecond, "second-moment root");
        float denominator = Add(secondMomentRoot, parameterPlan.OptimizerEpsilon, "AdamW denominator");
        float adaptiveDirection = Divide(correctedFirst, denominator, "adaptive direction");

        // theta' = theta*decay_multiplier - learning_rate*m_hat/(sqrt(v_hat)+epsilon).
        float decayedParameter = Multiply(masterParameter, parameterPlan.DecayMultiplier, "decayed parameter");
        float adaptiveDelta = Multiply(parameterPlan.LearningRate, adaptiveDirection, "adaptive delta");
        float nextMasterParameter = Subtract(decayedParameter, adaptiveDelta, "master parameter");
        return new AdamWElementUpdate(nextMasterParameter, nextFirstMoment, nextSecondMoment);
    }

    /// <summary>
    /// Applies one uniform-cohort AdamW update across contiguous spans using noncontracting binary32 SIMD
    /// arithmetic and exact scalar fault replay whenever any input or intermediate is invalid.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ApplyBlock(
        AdamWParameterUpdatePlan parameterPlan,
        AdamWCohortUpdatePlan cohortPlan,
        Span<float> masterParameters,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoments,
        Span<float> secondMoments
    )
    {
        int length = masterParameters.Length;
        if (gradients.Length != length || firstMoments.Length != length || secondMoments.Length != length)
        {
            throw new ArgumentException("AdamW update spans must have equal length.");
        }

        int processed = 0;
        if (Vector512.IsHardwareAccelerated && length >= Vector512<float>.Count)
        {
            processed = AdamWVector512Update.Apply(
                parameterPlan,
                cohortPlan,
                masterParameters,
                gradients,
                firstMoments,
                secondMoments
            );
        }
        else if (Vector.IsHardwareAccelerated && length >= Vector<float>.Count)
        {
            processed = ApplyVectorized(
                parameterPlan,
                cohortPlan,
                masterParameters,
                gradients,
                firstMoments,
                secondMoments
            );
        }

        if (processed < length)
        {
            ApplyScalarRange(
                parameterPlan,
                cohortPlan,
                masterParameters[processed..],
                gradients[processed..],
                firstMoments[processed..],
                secondMoments[processed..]
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int ApplyVectorized(
        AdamWParameterUpdatePlan parameterPlan,
        AdamWCohortUpdatePlan cohortPlan,
        Span<float> masterParameters,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoments,
        Span<float> secondMoments
    )
    {
        int vectorWidth = Vector<float>.Count;
        int vectorLimit = masterParameters.Length - vectorWidth;
        AdamWVectorPlan vectorPlan = new(parameterPlan, cohortPlan);
        Vector<uint> magnitudeMask = new(OptimizerQ8Binary32Arithmetic.MagnitudeMask);
        Vector<uint> exponentMask = new(OptimizerQ8Binary32Arithmetic.ExponentMask);

        int index = 0;
        for (; index <= vectorLimit; index += vectorWidth)
        {
            if (
                !TryApplyVectorSlice(
                    in vectorPlan,
                    magnitudeMask,
                    exponentMask,
                    masterParameters.Slice(index, vectorWidth),
                    gradients.Slice(index, vectorWidth),
                    firstMoments.Slice(index, vectorWidth),
                    secondMoments.Slice(index, vectorWidth)
                )
            )
            {
                ApplyScalarRange(
                    parameterPlan,
                    cohortPlan,
                    masterParameters.Slice(index, vectorWidth),
                    gradients.Slice(index, vectorWidth),
                    firstMoments.Slice(index, vectorWidth),
                    secondMoments.Slice(index, vectorWidth)
                );
            }
        }

        return index;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool TryApplyVectorSlice(
        in AdamWVectorPlan plan,
        Vector<uint> magnitudeMask,
        Vector<uint> exponentMask,
        Span<float> masterParameterSlice,
        ReadOnlySpan<float> gradientSlice,
        Span<float> firstMomentSlice,
        Span<float> secondMomentSlice
    )
    {
        Vector<float> masterParameter = new(masterParameterSlice);
        Vector<float> gradient = new(gradientSlice);
        Vector<float> firstMoment = new(firstMomentSlice);
        Vector<float> secondMoment = new(secondMomentSlice);

        // Execute the exact 15 noncontracting IEEE 754 binary32 RNE operations in scalar order.
        Vector<float> firstDecay = plan.BetaOne * firstMoment;
        Vector<float> firstInnovation = plan.OneMinusBetaOne * gradient;
        Vector<float> nextFirstMoment = firstDecay + firstInnovation;

        Vector<float> gradientSquare = gradient * gradient;
        Vector<float> secondDecay = plan.BetaTwo * secondMoment;
        Vector<float> secondInnovation = plan.OneMinusBetaTwo * gradientSquare;
        Vector<float> nextSecondMoment = secondDecay + secondInnovation;

        Vector<float> correctedFirst = nextFirstMoment / plan.FirstCorrection;
        Vector<float> correctedSecond = nextSecondMoment / plan.SecondCorrection;
        Vector<float> secondMomentRoot = Vector.SquareRoot(correctedSecond);
        Vector<float> denominator = secondMomentRoot + plan.OptimizerEpsilon;
        Vector<float> adaptiveDirection = correctedFirst / denominator;

        Vector<float> decayedParameter = masterParameter * plan.DecayMultiplier;
        Vector<float> adaptiveDelta = plan.LearningRate * adaptiveDirection;
        Vector<float> nextMasterParameter = decayedParameter - adaptiveDelta;

        // Track every input and every intermediate so no NaN or infinity can be masked by a later step.
        Vector<uint> maxMagnitude = TrackMagnitude(Vector<uint>.Zero, masterParameter, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, gradient, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, firstMoment, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, secondMoment, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, firstDecay, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, firstInnovation, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, nextFirstMoment, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, gradientSquare, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, secondDecay, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, secondInnovation, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, nextSecondMoment, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, correctedFirst, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, correctedSecond, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, secondMomentRoot, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, denominator, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, adaptiveDirection, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, decayedParameter, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, adaptiveDelta, magnitudeMask);
        maxMagnitude = TrackMagnitude(maxMagnitude, nextMasterParameter, magnitudeMask);

        if (
            Vector.GreaterThanOrEqualAny(maxMagnitude, exponentMask)
            || Vector.LessThanAny(secondMoment, Vector<float>.Zero)
        )
        {
            return false;
        }

        nextMasterParameter.CopyTo(masterParameterSlice);
        nextFirstMoment.CopyTo(firstMomentSlice);
        nextSecondMoment.CopyTo(secondMomentSlice);
        return true;
    }

    private readonly struct AdamWVectorPlan(AdamWParameterUpdatePlan parameterPlan, AdamWCohortUpdatePlan cohortPlan)
    {
        internal readonly Vector<float> BetaOne = new(parameterPlan.BetaOne);
        internal readonly Vector<float> BetaTwo = new(parameterPlan.BetaTwo);
        internal readonly Vector<float> OneMinusBetaOne = new(parameterPlan.OneMinusBetaOne);
        internal readonly Vector<float> OneMinusBetaTwo = new(parameterPlan.OneMinusBetaTwo);
        internal readonly Vector<float> LearningRate = new(parameterPlan.LearningRate);
        internal readonly Vector<float> OptimizerEpsilon = new(parameterPlan.OptimizerEpsilon);
        internal readonly Vector<float> DecayMultiplier = new(parameterPlan.DecayMultiplier);
        internal readonly Vector<float> FirstCorrection = new(cohortPlan.FirstCorrection);
        internal readonly Vector<float> SecondCorrection = new(cohortPlan.SecondCorrection);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector<uint> TrackMagnitude(
        Vector<uint> currentMaximum,
        Vector<float> values,
        Vector<uint> magnitudeMask
    )
    {
        return Vector.Max(currentMaximum, Vector.AsVectorUInt32(values) & magnitudeMask);
    }

    internal static void ApplyScalarRange(
        AdamWParameterUpdatePlan parameterPlan,
        AdamWCohortUpdatePlan cohortPlan,
        Span<float> masterParameters,
        ReadOnlySpan<float> gradients,
        Span<float> firstMoments,
        Span<float> secondMoments
    )
    {
        for (int index = 0; index < masterParameters.Length; index++)
        {
            AdamWElementUpdate update = Apply(
                parameterPlan,
                cohortPlan,
                masterParameters[index],
                gradients[index],
                firstMoments[index],
                secondMoments[index]
            );
            masterParameters[index] = update.MasterParameter;
            firstMoments[index] = update.FirstMoment;
            secondMoments[index] = update.SecondMoment;
        }
    }
}
