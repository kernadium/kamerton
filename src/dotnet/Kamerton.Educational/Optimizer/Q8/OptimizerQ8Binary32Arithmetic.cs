using System;
using System.Numerics;
using Kamerton.OptimizerSupport;

namespace Kamerton.Educational.Optimizer.Q8;

/// <summary>Performs q8 codec division and multiplication with exact binary32 RNE.</summary>
/// <remarks>
/// BigInteger preserves exact binary32 ratios, ties, subnormals and signed zero independently of the processor's
/// underflow mode.
/// </remarks>
internal readonly struct OptimizerQ8Binary32Arithmetic : IOptimizerQ8Binary32Arithmetic
{
    // Contract: these are the IEEE 754 binary32 field widths and exponents. Changing one changes
    // persisted q8 producer bytes or decoded logical moments on rounding-sensitive inputs.
    internal const uint SignBit = 1U << 31;
    internal const uint MagnitudeMask = SignBit - 1U;
    private const int FractionBitCount = 23;
    private const int ExponentBias = 127;
    private const int MinimumNormalExponent = -126;
    private const int SubnormalScalePower = 149;
    private const uint FractionMask = (1U << FractionBitCount) - 1U;
    private const uint ImplicitBit = 1U << FractionBitCount;
    private const uint SignificandCarry = 1U << (FractionBitCount + 1);

    public static float DivideRoundToEven(float numerator, float denominator)
    {
        Binary32Ratio left = Binary32Ratio.FromValue(numerator);
        Binary32Ratio right = Binary32Ratio.FromValue(denominator);
        return RoundRational(
            left.Numerator * right.Denominator,
            left.Denominator * right.Numerator,
            left.Negative != right.Negative
        );
    }

    public static float MultiplyRoundToEven(float leftValue, float rightValue)
    {
        Binary32Ratio left = Binary32Ratio.FromValue(leftValue);
        Binary32Ratio right = Binary32Ratio.FromValue(rightValue);
        return RoundRational(
            left.Numerator * right.Numerator,
            left.Denominator * right.Denominator,
            left.Negative != right.Negative
        );
    }

    private static float RoundRational(BigInteger numerator, BigInteger denominator, bool negativeZero)
    {
        bool negative = numerator.Sign < 0 || (numerator.IsZero && negativeZero);
        BigInteger magnitude = BigInteger.Abs(numerator);
        BigInteger magnitudeBits = BigInteger.Zero;
        if (!magnitude.IsZero)
        {
            int exponent = FloorLog2Ratio(magnitude, denominator);
            if (exponent < MinimumNormalExponent)
            {
                magnitudeBits = RoundScaledRatioToEven(magnitude, denominator, SubnormalScalePower);
            }
            else
            {
                BigInteger significand = RoundScaledRatioToEven(magnitude, denominator, FractionBitCount - exponent);
                int carry = significand >= SignificandCarry ? 1 : 0;
                exponent += carry;
                significand >>= carry;
                int biasedExponent = exponent - MinimumNormalExponent + 1;
                magnitudeBits = ((BigInteger)biasedExponent << FractionBitCount) | (significand - ImplicitBit);
            }
        }

        uint rawBits = checked((uint)magnitudeBits) | (negative ? SignBit : 0U);
        return BitConverter.UInt32BitsToSingle(rawBits);
    }

    private static BigInteger RoundScaledRatioToEven(BigInteger numerator, BigInteger denominator, int power)
    {
        if (power >= 0)
        {
            numerator <<= power;
        }
        else
        {
            denominator <<= -power;
        }

        BigInteger quotient = BigInteger.DivRem(numerator, denominator, out BigInteger remainder);
        BigInteger doubledRemainder = remainder << 1;
        if (doubledRemainder > denominator || (doubledRemainder == denominator && !quotient.IsEven))
        {
            quotient += BigInteger.One;
        }

        return quotient;
    }

    private static int FloorLog2Ratio(BigInteger numerator, BigInteger denominator)
    {
        int exponent = checked((int)(numerator.GetBitLength() - denominator.GetBitLength()));
        bool belowPower =
            exponent >= 0 ? numerator < (denominator << exponent) : (numerator << -exponent) < denominator;
        return exponent - (belowPower ? 1 : 0);
    }

    private readonly record struct Binary32Ratio(BigInteger Numerator, BigInteger Denominator, bool Negative)
    {
        internal static Binary32Ratio FromValue(float value)
        {
            uint rawBits = BitConverter.SingleToUInt32Bits(value);
            bool negative = (rawBits & SignBit) != 0U;
            uint exponentField = (rawBits >> FractionBitCount) & 0xFFU;
            uint fraction = rawBits & FractionMask;
            uint significand = exponentField == 0U ? fraction : ImplicitBit | fraction;
            int exponent =
                exponentField == 0U
                    ? -SubnormalScalePower
                    : checked((int)exponentField - ExponentBias - FractionBitCount);
            BigInteger numerator = negative ? -(BigInteger)significand : significand;
            return exponent >= 0
                ? new Binary32Ratio(numerator << exponent, BigInteger.One, negative)
                : new Binary32Ratio(numerator, BigInteger.One << -exponent, negative);
        }
    }
}
