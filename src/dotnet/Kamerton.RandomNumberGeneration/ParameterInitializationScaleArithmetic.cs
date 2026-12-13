using System;
using System.Numerics;

namespace Kamerton.RandomNumberGeneration;

/// <summary>Exact PRNG-001 binary32 arithmetic used only by parameter scale generation.</summary>
internal static class ParameterInitializationScaleArithmetic
{
    private const uint MinimumResultBits = 0x3780_0000U;
    private const uint OneBits = 0x3F80_0000U;
    private const uint SignificandMask = 0x007F_FFFFU;
    private const uint ImplicitSignificandBit = 0x0080_0000U;
    private const int Binary32SignificandBits = 24;
    private const int Binary32DyadicBias = 150;

    internal static float GetEffectiveScale(int fanIn, int? downProjectionBlockCount)
    {
        float baseScale = InverseSquareRoot(fanIn);
        if (downProjectionBlockCount is null)
        {
            return baseScale;
        }

        float depthScale = InverseSquareRoot(downProjectionBlockCount.Value);
        return MultiplyPositiveNormal(baseScale, depthScale);
    }

    internal static float InverseSquareRoot(int positiveInteger)
    {
        if (positiveInteger <= 0)
        {
            throw new RandomInputException(
                "Inverse-square-root input must be a positive signed-32-bit integer.",
                nameof(positiveInteger)
            );
        }

        uint lowerBits = FindLowerNeighbor(checked((uint)positiveInteger));
        if (lowerBits == OneBits)
        {
            return 1.0F;
        }

        uint upperBits = lowerBits + 1U;
        int midpointComparison = CompareInverseSquareRootToMidpoint(
            checked((uint)positiveInteger),
            lowerBits,
            upperBits
        );
        uint roundedBits = midpointComparison switch
        {
            < 0 => lowerBits,
            > 0 => upperBits,
            _ => (lowerBits & 1U) == 0U ? lowerBits : upperBits,
        };
        return BitConverter.UInt32BitsToSingle(roundedBits);
    }

    internal static float MultiplyPositiveNormal(float left, float right)
    {
        uint leftBits = RequirePositiveNormal(left, nameof(left));
        uint rightBits = RequirePositiveNormal(right, nameof(right));
        ulong leftSignificand = Significand(leftBits);
        ulong rightSignificand = Significand(rightBits);
        ulong exactProduct = checked(leftSignificand * rightSignificand);
        int highestBitIndex = 63 - BitOperations.LeadingZeroCount(exactProduct);
        int roundingShift = highestBitIndex - (Binary32SignificandBits - 1);
        ulong roundedSignificand = RoundRightToNearestEven(exactProduct, roundingShift);
        int dyadicExponent = Exponent(leftBits) + Exponent(rightBits) - (2 * Binary32DyadicBias) + roundingShift;

        if (roundedSignificand == (1UL << Binary32SignificandBits))
        {
            roundedSignificand >>= 1;
            dyadicExponent++;
        }

        int resultExponent = dyadicExponent + Binary32DyadicBias;
        if (resultExponent is <= 0 or >= 255)
        {
            throw new RandomInputException(
                "Parameter-scale product must remain a positive normal binary32 value.",
                nameof(right)
            );
        }

        uint resultBits = checked((uint)resultExponent << 23) | checked((uint)roundedSignificand & SignificandMask);
        return BitConverter.UInt32BitsToSingle(resultBits);
    }

    private static uint FindLowerNeighbor(uint positiveInteger)
    {
        uint lower = MinimumResultBits;
        uint upper = OneBits;
        while (lower < upper)
        {
            uint midpoint = lower + ((upper - lower + 1U) >> 1);
            if (IsAtOrBelowInverseSquareRoot(positiveInteger, midpoint))
            {
                lower = midpoint;
            }
            else
            {
                upper = midpoint - 1U;
            }
        }

        return lower;
    }

    private static bool IsAtOrBelowInverseSquareRoot(uint positiveInteger, uint valueBits)
    {
        UInt128 significand = Significand(valueBits);
        UInt128 scaledSquare = checked((UInt128)positiveInteger * significand * significand);
        int dyadicExponent = Exponent(valueBits) - Binary32DyadicBias;
        UInt128 unit = UInt128.One << checked(-2 * dyadicExponent);
        return scaledSquare <= unit;
    }

    private static int CompareInverseSquareRootToMidpoint(uint positiveInteger, uint lowerBits, uint upperBits)
    {
        int lowerExponent = Exponent(lowerBits) - Binary32DyadicBias;
        int upperExponent = Exponent(upperBits) - Binary32DyadicBias;
        int commonExponent = lowerExponent < upperExponent ? lowerExponent : upperExponent;
        UInt128 lowerSignificand = (UInt128)Significand(lowerBits) << (lowerExponent - commonExponent);
        UInt128 upperSignificand = (UInt128)Significand(upperBits) << (upperExponent - commonExponent);
        UInt128 midpointSignificand = lowerSignificand + upperSignificand;
        int midpointExponent = commonExponent - 1;
        UInt128 scaledMidpointSquare = checked((UInt128)positiveInteger * midpointSignificand * midpointSignificand);
        UInt128 unit = UInt128.One << checked(-2 * midpointExponent);

        // x=1/sqrt(n): n*midpoint^2 > 1 means x is below the midpoint.
        return scaledMidpointSquare > unit ? -1
            : scaledMidpointSquare < unit ? 1
            : 0;
    }

    private static ulong RoundRightToNearestEven(ulong value, int shift)
    {
        ulong retained = value >> shift;
        ulong remainderMask = (1UL << shift) - 1UL;
        ulong remainder = value & remainderMask;
        ulong halfway = 1UL << (shift - 1);
        return remainder > halfway || (remainder == halfway && (retained & 1UL) != 0UL) ? retained + 1UL : retained;
    }

    private static uint RequirePositiveNormal(float value, string parameterName)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        int exponent = Exponent(bits);
        return (bits & 0x8000_0000U) == 0U && exponent is > 0 and < 255
            ? bits
            : throw new RandomInputException(
                "Parameter scale must be a positive normal binary32 value.",
                parameterName
            );
    }

    private static int Exponent(uint bits)
    {
        return checked((int)((bits >> 23) & 0xFFU));
    }

    private static uint Significand(uint bits)
    {
        return ImplicitSignificandBit | (bits & SignificandMask);
    }
}
