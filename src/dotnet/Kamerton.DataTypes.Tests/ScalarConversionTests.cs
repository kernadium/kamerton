using System;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.DataTypes.Tests;

/// <summary>Verifies exact family-shared scalar conversion and strict refusal.</summary>
public sealed class WhenAScalarIsConverted
{
    /// <summary>Verifies midpoint parity, signed zero, and direct bfloat16 conversion.</summary>
    /// <param name="sourceBits">The exact finite binary64 source bits.</param>
    /// <param name="destinationDTypeValue">The selected destination dtype.</param>
    /// <param name="expectedBits">The exact expected destination bits.</param>
    [Theory]
    [InlineData(0x3FF0_0000_1000_0000UL, (int)ElementDType.Binary32, 0x3F80_0000UL, Label = "fp32_even_midpoint")]
    [InlineData(0x8000_0000_0000_0000UL, (int)ElementDType.Binary32, 0x8000_0000UL, Label = "fp32_negative_zero")]
    [InlineData(
        0x3FF0_1000_0800_0000UL,
        (int)ElementDType.BFloat16,
        0x3F81UL,
        Label = "bf16_direct_double_rounding_witness"
    )]
    public void ShouldReturnExactBitsWhenFiniteBoundaryIsConverted(
        ulong sourceBits,
        int destinationDTypeValue,
        ulong expectedBits
    )
    {
        // Given: One finite binary64 boundary and an exact destination route.
        double source = BitConverter.UInt64BitsToDouble(sourceBits);
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;

        // When: The family facade converts directly from binary64.
        ulong observedBits = destinationDType switch
        {
            ElementDType.Binary32 => BitConverter.SingleToUInt32Bits(
                DataTypeOperations.ConvertScalarToBinary32(source)
            ),
            ElementDType.BFloat16 => BitConverter.BFloat16ToUInt16Bits(
                DataTypeOperations.ConvertScalarToBFloat16(source)
            ),
            _ => throw new InvalidOperationException("Test destination is outside the two routes."),
        };

        // Then: Direct round-to-nearest-even produces the exact retained bits.
        Assert.Equal(expectedBits, observedBits);
    }

    /// <summary>Verifies source non-finites and finite result overflow never publish success.</summary>
    [Fact]
    public void ShouldRefuseWhenSourceOrRoundedResultIsNonFinite()
    {
        // Given: A non-finite source and finite values that overflow each destination.
        double nonFiniteSource = double.PositiveInfinity;
        double binary32Overflow = BitConverter.UInt64BitsToDouble(0x47EF_FFFF_F000_0000UL);
        double bfloat16Overflow = BitConverter.UInt64BitsToDouble(0x47EF_F000_0000_0000UL);

        // When: Strict scalar conversion attempts each invalid route.
        void ConvertSource()
        {
            _ = DataTypeOperations.ConvertScalarToBinary32(nonFiniteSource);
        }

        void ConvertBinary32Overflow()
        {
            _ = DataTypeOperations.ConvertScalarToBinary32(binary32Overflow);
        }

        void ConvertBFloat16Overflow()
        {
            _ = DataTypeOperations.ConvertScalarToBFloat16(bfloat16Overflow);
        }

        // Then: Every route refuses with the shared non-finite type.
        Assert.Throws<NonFiniteException>(ConvertSource);
        Assert.Throws<NonFiniteException>(ConvertBinary32Overflow);
        Assert.Throws<NonFiniteException>(ConvertBFloat16Overflow);
    }
}
