using System;
using System.Numerics;
using Kamerton.Educational.Kernels.NumericKernel;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Kernels;

/// <summary>Verifies exact NUMERICS-001 bfloat16 kernel stores.</summary>
public sealed class WhenBFloat16KernelStorageStores
{
    /// <summary>Verifies binary32-to-bfloat16 round-to-nearest-ties-to-even boundaries.</summary>
    /// <param name="sourceBitsValue">Exact finite binary32 source bits.</param>
    /// <param name="expectedBitsValue">Expected bfloat16 destination bits.</param>
    [Theory]
    [InlineData(0x3F80_7FFFU, 0x3F80, Label = "below-even-midpoint")]
    [InlineData(0x3F80_8000U, 0x3F80, Label = "even-midpoint")]
    [InlineData(0x3F80_8001U, 0x3F81, Label = "above-even-midpoint")]
    [InlineData(0x3F81_8000U, 0x3F82, Label = "odd-lower-midpoint")]
    [InlineData(0xBF80_8000U, 0xBF80, Label = "negative-even-midpoint")]
    public void ShouldRoundToNearestEvenWhenBinary32ValueIsStored(uint sourceBitsValue, int expectedBitsValue)
    {
        // Given: One exact finite binary32 value beside or at a bfloat16 midpoint.
        float source = BitConverter.UInt32BitsToSingle(sourceBitsValue);

        // When: The bfloat16 monomorphic kernel boundary stores the value.
        BFloat16 stored = BFloat16KernelStorage.Store(source, "test result");

        // Then: The retained bfloat16 bits implement round-to-nearest-ties-to-even.
        Assert.Equal(checked((ushort)expectedBitsValue), BitConverter.BFloat16ToUInt16Bits(stored));
    }

    /// <summary>Verifies exact widening of finite bfloat16 storage into the fp32 accumulator.</summary>
    [Fact]
    public void ShouldWidenExactlyWhenFiniteBFloat16ValueIsLoaded()
    {
        // Given: A finite negative bfloat16 value with nonzero fraction bits.
        BFloat16 stored = BitConverter.UInt16BitsToBFloat16(0xC12D);

        // When: The monomorphic kernel boundary loads the value.
        float observed = BFloat16KernelStorage.Load(stored, "test operand");

        // Then: Widening appends sixteen zero fraction bits without numerical substitution.
        Assert.Equal(0xC12D_0000U, BitConverter.SingleToUInt32Bits(observed));
    }

    /// <summary>Verifies strict refusal when a finite fp32 value would round to infinity.</summary>
    [Fact]
    public void ShouldRefuseWhenFiniteBinary32ValueRoundsToNonFiniteBFloat16()
    {
        // Given: The largest finite binary32 value, outside finite bfloat16 round-out range.
        float source = BitConverter.UInt32BitsToSingle(0x7F7F_FFFF);

        // When: The bfloat16 store attempts round-to-nearest-even.
        void Store()
        {
            _ = BFloat16KernelStorage.Store(source, "test result");
        }

        // Then: Ordinary execution refuses rather than publishing infinity.
        Assert.Throws<NonFiniteException>(Store);
    }
}
