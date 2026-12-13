using System;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Q8;

/// <summary>Performs q8 codec division and multiplication with exact binary32 RNE.</summary>
internal readonly struct OptimizerQ8Binary32Arithmetic : IOptimizerQ8Binary32Arithmetic
{
    // Contract: IEEE 754 binary32 sign, magnitude, and exponent bit masks used across q8 codec
    // validation and scale selection.
    internal const uint SignBit = 1U << 31;
    internal const uint MagnitudeMask = SignBit - 1U;
    internal const uint ExponentMask = 0x7F80_0000U;

    /// <summary>Divides two finite binary32 values with exact IEEE 754 binary32 RNE rounding.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float DivideRoundToEven(float numerator, float denominator)
    {
        if (!float.IsFinite(numerator) || !float.IsFinite(denominator))
        {
            throw new OptimizerException("Exact q8 arithmetic requires finite binary32 operands.");
        }

        if (denominator == 0.0F)
        {
            throw new DivideByZeroException("The q8 scale denominator must be nonzero.");
        }

        // Single-precision hardware division executes IEEE 754 binary32 RNE directly on all finite
        // operands, including subnormals, ties, signed zeros, and overflows, with no FMA contraction.
        return numerator / denominator;
    }

    /// <summary>Multiplies two finite binary32 values with exact IEEE 754 binary32 RNE rounding.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float MultiplyRoundToEven(float leftValue, float rightValue)
    {
        if (!float.IsFinite(leftValue) || !float.IsFinite(rightValue))
        {
            throw new OptimizerException("Exact q8 arithmetic requires finite binary32 operands.");
        }

        // Single-precision hardware multiplication executes IEEE 754 binary32 RNE directly on all finite
        // operands, including subnormals, ties, signed zeros, and overflows, with no FMA contraction.
        return leftValue * rightValue;
    }
}
