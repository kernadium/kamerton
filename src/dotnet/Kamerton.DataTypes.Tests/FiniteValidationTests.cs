using System;
using System.Numerics;
using Xunit;

namespace Kamerton.DataTypes.Tests;

/// <summary>Verifies the pure NUMERICS-001 non-finite primitive.</summary>
public sealed class WhenStrictFiniteValidationExecutes
{
    /// <summary>Verifies representative finite values from every floating representation.</summary>
    [Fact]
    public void ShouldAcceptWhenEveryFloatingRepresentationIsFinite()
    {
        // Given: Representative finite values for every supported floating representation.
        BFloat16 bfloat16 = BitConverter.UInt16BitsToBFloat16(0x3F80);

        // When: Each value and raw-bit representation undergoes strict finite validation.
        Exception? error = Record.Exception(() =>
        {
            DataTypeOperations.ValidateFinite(1.0D, "fp64");
            DataTypeOperations.ValidateFinite(1.0F, "fp32");
            DataTypeOperations.ValidateFinite(bfloat16, "bf16");
            DataTypeOperations.ValidateFiniteBinary32Bits(0x3F80_0000, "fp32 bits");
            DataTypeOperations.ValidateFiniteBFloat16Bits(0x3F80, "bf16 bits");
        });

        // Then: Every finite representation is accepted without error.
        Assert.Null(error);
    }

    /// <summary>Verifies binary64 NaN and infinities refuse.</summary>
    /// <param name="bits">The exact non-finite binary64 bits.</param>
    [Theory]
    [InlineData(0x7FF8_0000_0000_0001UL, Label = "nan")]
    [InlineData(0x7FF0_0000_0000_0000UL, Label = "positive_infinity")]
    [InlineData(0xFFF0_0000_0000_0000UL, Label = "negative_infinity")]
    public void ShouldRefuseWhenBinary64ValueIsNonFinite(ulong bits)
    {
        // Given: A binary64 value carrying parameterized NaN or infinity bits.
        double value = BitConverter.UInt64BitsToDouble(bits);

        // When: Strict finite validation examines the binary64 value.
        void Validate()
        {
            DataTypeOperations.ValidateFinite(value, "fp64");
        }

        // Then: Validation refuses the non-finite binary64 value.
        Assert.Throws<NonFiniteException>(Validate);
    }

    /// <summary>Verifies binary32 NaN and infinities refuse.</summary>
    /// <param name="bits">The exact non-finite binary32 bits.</param>
    [Theory]
    [InlineData(0x7FC0_0001U, Label = "nan")]
    [InlineData(0x7F80_0000U, Label = "positive_infinity")]
    [InlineData(0xFF80_0000U, Label = "negative_infinity")]
    public void ShouldRefuseWhenBinary32ValueIsNonFinite(uint bits)
    {
        // Given: A binary32 value carrying parameterized NaN or infinity bits.
        float value = BitConverter.UInt32BitsToSingle(bits);

        // When: Strict finite validation examines the binary32 value.
        void Validate()
        {
            DataTypeOperations.ValidateFinite(value, "fp32");
        }

        // Then: Validation refuses the non-finite binary32 value.
        Assert.Throws<NonFiniteException>(Validate);
    }

    /// <summary>Verifies bfloat16 NaN and infinities refuse.</summary>
    /// <param name="bitsValue">The exact non-finite bfloat16 bits.</param>
    [Theory]
    [InlineData(0x7FC1, Label = "nan")]
    [InlineData(0x7F80, Label = "positive_infinity")]
    [InlineData(0xFF80, Label = "negative_infinity")]
    public void ShouldRefuseWhenBFloat16ValueIsNonFinite(int bitsValue)
    {
        // Given: Raw bfloat16 bits encoding a parameterized NaN or infinity.
        ushort bits = checked((ushort)bitsValue);

        // When: Strict finite validation examines the bfloat16 bits.
        void Validate()
        {
            DataTypeOperations.ValidateFiniteBFloat16Bits(bits, "bf16");
        }

        // Then: Validation refuses the non-finite bfloat16 representation.
        Assert.Throws<NonFiniteException>(Validate);
    }
}
