using System;
using System.Numerics;
using Xunit;

namespace Kamerton.DataTypes.Tests;

/// <summary>Verifies vectorized finite-span validation across binary32 and bfloat16 lane and tail widths.</summary>
public sealed class FiniteSpanValidationTests
{
    /// <summary>Verifies vectorized binary32 finite checks detect nonfinite values at every lane and tail.</summary>
    /// <param name="length">The span length covering scalar, portable-SIMD, AVX-512, and tail widths.</param>
    /// <param name="faultIndex">The lane where a nonfinite value is placed, or -1 for an all-finite span.</param>
    [Theory]
    [InlineData(0, -1, Label = "empty")]
    [InlineData(1, -1, Label = "single-finite")]
    [InlineData(1, 0, Label = "single-nan")]
    [InlineData(7, 6, Label = "tail-inf")]
    [InlineData(16, 0, Label = "wide-lane-0")]
    [InlineData(16, 15, Label = "wide-lane-15")]
    [InlineData(35, -1, Label = "multi-wide-finite")]
    [InlineData(35, 34, Label = "multi-wide-tail-fault")]
    public void ShouldDetectBinary32NonFiniteValuesWhenSpanLengthsAndFaultPositionsVary(int length, int faultIndex)
    {
        // Given: A binary32 span spanning subnormals, signed zero, and extreme finite values.
        float[] values = new float[length];
        for (int index = 0; index < length; index++)
        {
            values[index] = (index % 5) switch
            {
                0 => -0.0F,
                1 => float.Epsilon,
                2 => -float.Epsilon,
                3 => float.MaxValue,
                _ => (((index * 23) % 79) - 39) / 16.0F,
            };
        }

        if (faultIndex >= 0)
        {
            values[faultIndex] = (faultIndex & 1) == 0 ? float.NaN : float.NegativeInfinity;
        }

        // When: FiniteSpanValidation evaluates the binary32 span.
        bool detected = FiniteSpanValidation.ContainsNonFinite(values);

        // Then: Detection matches whether a nonfinite lane was injected.
        Assert.Equal(faultIndex >= 0, detected);
    }

    /// <summary>Verifies vectorized bfloat16 finite checks detect nonfinite values at every lane and tail.</summary>
    /// <param name="length">The span length covering scalar, 16-lane, 32-lane, and tail widths.</param>
    /// <param name="faultIndex">The lane where a nonfinite bfloat16 word is placed, or -1 for all-finite.</param>
    [Theory]
    [InlineData(0, -1, Label = "empty")]
    [InlineData(1, 0, Label = "single-inf")]
    [InlineData(32, 0, Label = "wide-bf16-lane-0")]
    [InlineData(32, 31, Label = "wide-bf16-lane-31")]
    [InlineData(67, -1, Label = "multi-wide-bf16-finite")]
    [InlineData(67, 66, Label = "multi-wide-bf16-tail-nan")]
    public void ShouldDetectBFloat16NonFiniteValuesWhenSpanLengthsAndFaultPositionsVary(int length, int faultIndex)
    {
        // Given: A bfloat16 span containing finite subnormals, signed zero, and maximum finite words.
        BFloat16[] values = new BFloat16[length];
        for (int index = 0; index < length; index++)
        {
            ushort finiteBits = (index % 4) switch
            {
                0 => 0x0000,
                1 => 0x8000,
                2 => 0x0001,
                _ => 0x7F7F,
            };
            values[index] = BitConverter.UInt16BitsToBFloat16(finiteBits);
        }

        if (faultIndex >= 0)
        {
            ushort badBits = (faultIndex & 1) == 0 ? (ushort)0x7FC0 : (ushort)0xFF80;
            values[faultIndex] = BitConverter.UInt16BitsToBFloat16(badBits);
        }

        // When: FiniteSpanValidation evaluates the bfloat16 span.
        bool detected = FiniteSpanValidation.ContainsNonFinite(values);

        // Then: Detection matches whether a nonfinite bfloat16 lane was injected.
        Assert.Equal(faultIndex >= 0, detected);
    }
}
