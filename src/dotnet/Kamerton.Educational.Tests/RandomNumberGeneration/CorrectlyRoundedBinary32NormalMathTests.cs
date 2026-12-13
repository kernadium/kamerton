using System;
using Kamerton.Educational.Engine.ScalarSemantics;
using Kamerton.Educational.Tests.ScalarSemantics;
using Kamerton.RandomNumberGeneration;
using Xunit;

namespace Kamerton.Educational.Tests.RandomNumberGeneration;

/// <summary>Verifies the admitted hardware/CORE-MATH binary32 provider.</summary>
public sealed class WhenCorrectlyRoundedBinary32NormalMathEvaluates : PositiveFiniteLogarithmSuite
{
    /// <summary>Verifies provider wiring reaches every authenticated CORE-MATH logarithm row.</summary>
    protected override float EvaluatePositiveFiniteLogarithm(float input)
    {
        return CreateProvider().Log32(input);
    }

    /// <summary>Replays every retained finite, nonzero-denominator division row.</summary>
    [Theory]
    [InlineData(0x3F80_0000U, 0x4040_0000U, 0x3EAA_AAABU, Label = "one-third")]
    [InlineData(0xBF80_0000U, 0x4040_0000U, 0xBEAA_AAABU, Label = "negative-one-third")]
    [InlineData(0x0080_0000U, 0x4000_0000U, 0x0040_0000U, Label = "minimum-normal-half")]
    [InlineData(0x0000_0001U, 0x4000_0000U, 0x0000_0000U, Label = "subnormal-tie-zero")]
    [InlineData(0x0000_0003U, 0x4000_0000U, 0x0000_0002U, Label = "subnormal-tie-even")]
    [InlineData(0x7F7F_FFFFU, 0x3F00_0000U, 0x7F80_0000U, Label = "finite-overflow")]
    [InlineData(0x7F7F_FFFFU, 0x0000_0001U, 0x7F80_0000U, Label = "subnormal-overflow")]
    [InlineData(0x8000_0000U, 0x4040_0000U, 0x8000_0000U, Label = "negative-zero")]
    public void ShouldMatchAuthenticatedBitsWhenFiniteValuesAreDivided(
        uint numeratorBits,
        uint denominatorBits,
        uint expectedBits
    )
    {
        // Given: The admitted provider and an authenticated finite division row.
        CorrectlyRoundedBinary32NormalMath provider = CreateProvider();
        float numerator = BitConverter.UInt32BitsToSingle(numeratorBits);
        float denominator = BitConverter.UInt32BitsToSingle(denominatorBits);

        // When: The provider divides the binary32 operands.
        float observed = provider.Divide32(numerator, denominator);

        // Then: The observed quotient bits match the authenticated result.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Replays every retained finite, nonnegative square-root row.</summary>
    [Theory]
    [InlineData(0x0000_0000U, 0x0000_0000U, Label = "positive-zero")]
    [InlineData(0x8000_0000U, 0x8000_0000U, Label = "negative-zero")]
    [InlineData(0x0000_0001U, 0x1A35_04F3U, Label = "minimum-subnormal")]
    [InlineData(0x007F_FFFFU, 0x1FFF_FFFFU, Label = "maximum-subnormal")]
    [InlineData(0x0080_0000U, 0x2000_0000U, Label = "minimum-normal")]
    [InlineData(0x0080_0001U, 0x2000_0000U, Label = "minimum-normal-successor")]
    [InlineData(0x3F00_0000U, 0x3F35_04F3U, Label = "one-half")]
    [InlineData(0x3F7F_FFFFU, 0x3F7F_FFFFU, Label = "one-predecessor")]
    [InlineData(0x3F80_0000U, 0x3F80_0000U, Label = "one")]
    [InlineData(0x3F80_0001U, 0x3F80_0000U, Label = "one-successor")]
    [InlineData(0x4000_0000U, 0x3FB5_04F3U, Label = "two")]
    [InlineData(0x4040_0000U, 0x3FDD_B3D7U, Label = "three")]
    [InlineData(0x7F7F_FFFFU, 0x5F7F_FFFFU, Label = "maximum-finite")]
    public void ShouldMatchAuthenticatedBitsWhenFiniteValueSquareRootIsTaken(uint inputBits, uint expectedBits)
    {
        // Given: The admitted provider and an authenticated nonnegative square-root row.
        CorrectlyRoundedBinary32NormalMath provider = CreateProvider();
        float input = BitConverter.UInt32BitsToSingle(inputBits);

        // When: The provider computes the binary32 square root.
        float observed = provider.SquareRoot32(input);

        // Then: The observed square-root bits match the authenticated result.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Verifies division refuses unrepresentable provider-domain inputs.</summary>
    [Theory]
    [InlineData(0x7F80_0000U, 0x3F80_0000U, "numerator", Label = "infinite-numerator")]
    [InlineData(0x7FC0_0001U, 0x3F80_0000U, "numerator", Label = "nan-numerator")]
    [InlineData(0x3F80_0000U, 0x7F80_0000U, "denominator", Label = "infinite-denominator")]
    [InlineData(0x3F80_0000U, 0x0000_0000U, "denominator", Label = "positive-zero-denominator")]
    [InlineData(0x3F80_0000U, 0x8000_0000U, "denominator", Label = "negative-zero-denominator")]
    public void ShouldRefuseWhenDivisionInputIsOutsideProviderDomain(
        uint numeratorBits,
        uint denominatorBits,
        string expectedParameterName
    )
    {
        // Given: The admitted provider and division operands outside its finite domain.
        CorrectlyRoundedBinary32NormalMath provider = CreateProvider();
        float numerator = BitConverter.UInt32BitsToSingle(numeratorBits);
        float denominator = BitConverter.UInt32BitsToSingle(denominatorBits);

        // When: The provider attempts the inadmissible division.
        RandomInputException error = Assert.Throws<RandomInputException>(() =>
            provider.Divide32(numerator, denominator)
        );

        // Then: Division refuses the exact offending parameter.
        Assert.Equal(expectedParameterName, error.ParamName);
    }

    /// <summary>Verifies square root refuses negative or non-finite inputs.</summary>
    [Theory]
    [InlineData(0x8000_0001U, Label = "negative-subnormal")]
    [InlineData(0xBF80_0000U, Label = "negative-one")]
    [InlineData(0x7F80_0000U, Label = "positive-infinity")]
    [InlineData(0x7FC0_0001U, Label = "nan")]
    public void ShouldRefuseWhenSquareRootInputIsOutsideProviderDomain(uint inputBits)
    {
        // Given: The admitted provider and a negative or non-finite square-root input.
        CorrectlyRoundedBinary32NormalMath provider = CreateProvider();
        float input = BitConverter.UInt32BitsToSingle(inputBits);

        // When: The provider attempts the inadmissible square root.
        RandomInputException error = Assert.Throws<RandomInputException>(() => provider.SquareRoot32(input));

        // Then: Square-root evaluation refuses the input value.
        Assert.Equal("value", error.ParamName);
    }

    private static CorrectlyRoundedBinary32NormalMath CreateProvider()
    {
        StrictScalarSemanticsAssessment assessment = StrictScalarSemantics.Evaluate(
            new StrictScalarSemanticsTestOperations()
        );
        return CorrectlyRoundedBinary32NormalMath.Create(assessment.BatteryRevision);
    }
}
