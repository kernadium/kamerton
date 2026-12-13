using System;
using Xunit;

namespace Kamerton.RandomNumberGeneration.Tests;

/// <summary>Verifies the exact full24 closed-open binary32 conversion of the family leaf.</summary>
public sealed class WhenAWordIsConvertedToUniformFraction
{
    /// <summary>Verifies every frozen PRNG-001 full24 bit vector.</summary>
    [Theory]
    [InlineData(0x0000_0000U, 0x0000_0000U, Label = "zero")]
    [InlineData(0x0000_00FFU, 0x0000_0000U, Label = "low-byte-truncation")]
    [InlineData(0x0000_0100U, 0x3380_0000U, Label = "least-positive-step")]
    [InlineData(0x8000_0000U, 0x3F00_0000U, Label = "half")]
    [InlineData(0xFFFF_FFFFU, 0x3F7F_FFFFU, Label = "maximum")]
    public void ShouldMatchFrozenBitsWhenWordIsConverted(uint word, uint expectedBits)
    {
        // Given: a PRNG word and its frozen full24 binary32 encoding.

        // When: the family leaf converts the word to a closed-open uniform fraction.
        float observed = RandomNumberGeneration.UniformFraction(word);

        // Then: the fraction has the exact retained binary32 bits.
        Assert.Equal(expectedBits, BitConverter.SingleToUInt32Bits(observed));
    }
}
