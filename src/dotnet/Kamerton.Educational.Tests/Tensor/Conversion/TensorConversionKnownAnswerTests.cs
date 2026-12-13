using System;
using System.Collections.Generic;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.Conversion;

/// <summary>Verifies tensor conversion applies every finite generated direct-RNE KAT row.</summary>
public sealed class WhenTensorConversionKnownAnswersExecute
{
    /// <summary>Verifies both admitted tensor routes preserve the asset's exact result bits.</summary>
    [Fact]
    public void ShouldReturnExactBitsWhenEveryFiniteGeneratedKatRowIsConverted()
    {
        // Given: authenticated bindings for both generated direct-RNE tensor routes
        TensorConversionAuthorities binary32Authorities = TensorConversionTestContext.ResolveAuthorities(
            ElementDType.Binary32
        );
        TensorConversionAuthorities bfloat16Authorities = TensorConversionTestContext.ResolveAuthorities(
            ElementDType.BFloat16
        );

        // When: every finite fp32 and bf16 KAT row is converted
        (uint[] binary32Expected, uint[] binary32Actual) = ConvertFiniteKatRows<
            ScalarConversionBinary32KatRow,
            float,
            uint
        >(
            ScalarConversionKatFixture.Binary32Rows,
            row => row.SourceBits,
            row => row.ExpectedBits,
            bits => (bits & 0x7F80_0000U) == 0x7F80_0000U,
            binary32Authorities,
            BitConverter.SingleToUInt32Bits
        );
        (ushort[] bfloat16Expected, ushort[] bfloat16Actual) = ConvertFiniteKatRows<
            ScalarConversionBFloat16KatRow,
            BFloat16,
            ushort
        >(
            ScalarConversionKatFixture.BFloat16Rows,
            row => row.SourceBits,
            row => row.ExpectedBits,
            bits => (bits & 0x7F80U) == 0x7F80U,
            bfloat16Authorities,
            BitConverter.BFloat16ToUInt16Bits
        );

        // Then: both nonempty route outputs match their expected bits exactly
        Assert.NotEmpty(binary32Actual);
        Assert.NotEmpty(bfloat16Actual);
        Assert.Equal(binary32Expected, binary32Actual);
        Assert.Equal(bfloat16Expected, bfloat16Actual);
    }

    private static (TBits[] Expected, TBits[] Actual) ConvertFiniteKatRows<TRow, TStorage, TBits>(
        ReadOnlySpan<TRow> rows,
        Func<TRow, ulong> sourceBits,
        Func<TRow, TBits> expectedBits,
        Func<TBits, bool> isNonFinite,
        TensorConversionAuthorities authorities,
        Converter<TStorage, TBits> toBits
    )
        where TStorage : unmanaged
    {
        List<double> sourceValues = [];
        List<TBits> expected = [];
        foreach (TRow row in rows)
        {
            TBits bits = expectedBits(row);
            if (isNonFinite(bits))
            {
                continue;
            }

            sourceValues.Add(BitConverter.UInt64BitsToDouble(sourceBits(row)));
            expected.Add(bits);
        }

        TensorView source = TensorView.AdmitContiguous(
            sourceValues.ToArray(),
            new TensorShape([checked((ulong)sourceValues.Count)]),
            ElementDType.Binary64
        );
        TensorConversionResult result = TensorConversion.ConvertTensor(source, authorities.Binding);
        TBits[] actual = Array.ConvertAll(result.Destination.GetReadOnlyStorage<TStorage>().ToArray(), toBits);
        return (expected.ToArray(), actual);
    }
}
