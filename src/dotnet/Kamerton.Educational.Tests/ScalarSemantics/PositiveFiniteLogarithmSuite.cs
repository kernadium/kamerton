using System;
using Xunit;

namespace Kamerton.Educational.Tests.ScalarSemantics;

/// <summary>Shared positive-finite binary32 logarithm known-answer theory suite.</summary>
public abstract class PositiveFiniteLogarithmSuite
{
    /// <summary>Replays every positive-finite log32 row from the retained strict-math fixture.</summary>
    /// <remarks>
    /// Source fixture: <c>canonical-reference/tests/fixtures/strict_math/strict-math-kats.json</c>.
    /// </remarks>
    [Theory]
    [InlineData(0x0000_0001U, 0xC2CE_8ED0U, Label = "input-00000001")]
    [InlineData(0x007F_FFFFU, 0xC2AE_AC50U, Label = "input-007fffff")]
    [InlineData(0x0080_0000U, 0xC2AE_AC50U, Label = "input-00800000")]
    [InlineData(0x0080_0001U, 0xC2AE_AC50U, Label = "input-00800001")]
    [InlineData(0x3F00_0000U, 0xBF31_7218U, Label = "input-3f000000")]
    [InlineData(0x3F35_04F3U, 0xBEB1_7219U, Label = "input-3f3504f3")]
    [InlineData(0x3F7F_FFFFU, 0xB380_0000U, Label = "input-3f7fffff")]
    [InlineData(0x3F80_0000U, 0x0000_0000U, Label = "input-3f800000")]
    [InlineData(0x3F80_0001U, 0x33FF_FFFFU, Label = "input-3f800001")]
    [InlineData(0x4000_0000U, 0x3F31_7218U, Label = "input-40000000")]
    [InlineData(0x4120_0001U, 0x4013_5D8EU, Label = "input-41200001")]
    [InlineData(0x7F7F_FFFFU, 0x42B1_7218U, Label = "input-7f7fffff")]
    public void ShouldMatchAuthenticatedBitsWhenInputIsPositiveAndFinite(uint inputBits, uint expectedBits)
    {
        // Given: An authenticated positive-finite binary32 logarithm input.
        float input = BitConverter.UInt32BitsToSingle(inputBits);

        // When: The target binary32 logarithm evaluates the input.
        float result = EvaluatePositiveFiniteLogarithm(input);

        // Then: The result bits match the authenticated fixture exactly.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(result));
    }

    /// <summary>Evaluates the target binary32 logarithm for one positive-finite input.</summary>
    protected abstract float EvaluatePositiveFiniteLogarithm(float input);
}
