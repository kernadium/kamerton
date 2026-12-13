using System;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Initialization;

/// <summary>Verifies exact PRNG-001 integer scale arithmetic at domain boundaries.</summary>
public sealed class WhenAParameterInitializationScalePrimitiveIsEvaluated
{
    /// <summary>Verifies correctly rounded inverse-square-root bits across the signed-int domain.</summary>
    [Theory]
    [InlineData(1, 0x3F80_0000U, Label = "one")]
    [InlineData(2, 0x3F35_04F3U, Label = "irrational-two")]
    [InlineData(3, 0x3F13_CD3AU, Label = "irrational-three")]
    [InlineData(7, 0x3EC1_848FU, Label = "irrational-seven")]
    [InlineData(512, 0x3D35_04F3U, Label = "power-of-two-odd-exponent")]
    [InlineData(100_000_000, 0x38D1_B717U, Label = "maximum-block-count")]
    [InlineData(int.MaxValue, 0x37B5_04F3U, Label = "maximum-signed-int")]
    public void ShouldRoundToNearestEvenWhenInverseSquareRootIsEvaluated(int positiveInteger, uint expectedBits)
    {
        // Given: a positive integer and its correctly rounded reciprocal-root bits.

        // When: the integer inverse square root is evaluated in binary32.
        float observed = ParameterInitializationScaleArithmetic.InverseSquareRoot(positiveInteger);

        // Then: the result has the retained round-to-nearest-even encoding.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Verifies the positive-integer domain is closed before arithmetic.</summary>
    [Theory]
    [InlineData(0, Label = "zero")]
    [InlineData(-1, Label = "negative")]
    [InlineData(int.MinValue, Label = "minimum-signed-int")]
    public void ShouldRefuseWhenInverseSquareRootInputIsNotPositive(int value)
    {
        // Given: an integer outside the strictly positive arithmetic domain.

        // When: inverse-square-root evaluation is attempted.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            ParameterInitializationScaleArithmetic.InverseSquareRoot(value)
        );

        // Then: validation identifies the positive-integer argument.
        Assert.Equal("positiveInteger", error.ParamName);
    }

    /// <summary>Verifies exact significand multiplication including rounding across a binade.</summary>
    [Theory]
    [InlineData(0x3D35_04F3U, 0x3EB5_04F3U, 0x3C7F_FFFFU, Label = "fixture-round-down")]
    [InlineData(0x3CB5_04F3U, 0x3F00_0000U, 0x3C35_04F3U, Label = "exact-half")]
    [InlineData(0x37B5_04F3U, 0x37B5_04F3U, 0x2FFF_FFFFU, Label = "int-domain-floor")]
    [InlineData(0x3F35_04F3U, 0x3EE4_F92EU, 0x3EA1_E89BU, Label = "d1-round-up")]
    [InlineData(0x3F80_0002U, 0x3FA0_0000U, 0x3FA0_0002U, Label = "midpoint-retained-even")]
    [InlineData(0x3F80_0001U, 0x3FC0_0000U, 0x3FC0_0002U, Label = "midpoint-retained-odd")]
    public void ShouldRoundToNearestEvenWhenPositiveNormalScalesAreMultiplied(
        uint leftBits,
        uint rightBits,
        uint expectedBits
    )
    {
        // Given: two positive normal scales reconstructed from retained bit patterns.
        float left = BitConverter.UInt32BitsToSingle(leftBits);
        float right = BitConverter.UInt32BitsToSingle(rightBits);

        // When: the scales are multiplied with exact significand arithmetic.
        float observed = ParameterInitializationScaleArithmetic.MultiplyPositiveNormal(left, right);

        // Then: the product has the retained round-to-nearest-even encoding.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Verifies non-positive and non-normal factors never enter D1 arithmetic.</summary>
    [Theory]
    [InlineData(0x0000_0000U, Label = "positive-zero")]
    [InlineData(0x8000_0000U, Label = "negative-zero")]
    [InlineData(0x0000_0001U, Label = "positive-subnormal")]
    [InlineData(0xBF80_0000U, Label = "negative-one")]
    [InlineData(0x7F80_0000U, Label = "positive-infinity")]
    [InlineData(0x7FC0_0001U, Label = "nan")]
    public void ShouldRefuseWhenScaleFactorIsOutsidePositiveNormalDomain(uint invalidBits)
    {
        // Given: a non-positive or non-normal binary32 scale factor.
        float invalid = BitConverter.UInt32BitsToSingle(invalidBits);

        // When: the invalid factor is prepared for either multiplication operand.
        void MultiplyWithInvalidLeft()
        {
            _ = ParameterInitializationScaleArithmetic.MultiplyPositiveNormal(invalid, 1.0F);
        }

        void MultiplyWithInvalidRight()
        {
            _ = ParameterInitializationScaleArithmetic.MultiplyPositiveNormal(1.0F, invalid);
        }

        // Then: multiplication rejects the factor in both operand positions.
        Assert.Throws<RandomInputException>(MultiplyWithInvalidLeft);
        Assert.Throws<RandomInputException>(MultiplyWithInvalidRight);
    }
}
