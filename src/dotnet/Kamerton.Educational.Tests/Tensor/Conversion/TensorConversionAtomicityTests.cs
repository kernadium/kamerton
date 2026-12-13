using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.Tensor.Conversion;

/// <summary>Verifies strict late failures expose no partial tensor-conversion result.</summary>
public sealed class WhenTensorConversionFailsLate
{
    /// <summary>Verifies late source non-finites and finite overflow refuse atomically.</summary>
    /// <param name="lateSourceBits">The final binary64 source bits.</param>
    /// <param name="destinationDTypeValue">The authenticated destination route.</param>
    [Theory]
    [InlineData(0x7FF8_0000_0000_0001UL, (int)ElementDType.Binary32, Label = "fp32-late-nan")]
    [InlineData(0x7FF0_0000_0000_0000UL, (int)ElementDType.BFloat16, Label = "bf16-late-infinity")]
    [InlineData(0x47EF_FFFF_F000_0000UL, (int)ElementDType.Binary32, Label = "fp32-late-finite-overflow")]
    [InlineData(0x47EF_F000_0000_0000UL, (int)ElementDType.BFloat16, Label = "bf16-late-finite-overflow")]
    public void ShouldExposeNoPartialResultWhenLateElementIsNonFiniteOrOverflows(
        ulong lateSourceBits,
        int destinationDTypeValue
    )
    {
        // Given: a three-element fp64 source whose final element requires strict refusal
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;
        double[] sourceStorage = [1.0D, 2.0D, BitConverter.UInt64BitsToDouble(lateSourceBits)];
        TensorView source = TensorView.AdmitContiguous(sourceStorage, new TensorShape([3]), ElementDType.Binary64);
        TensorConversionAuthorities authorities = TensorConversionTestContext.ResolveAuthorities(destinationDType);
        TensorConversionResult? exposedResult = null;

        // When: conversion is attempted through the authenticated destination route
        void Convert()
        {
            exposedResult = TensorConversion.ConvertTensor(source, authorities.Binding);
        }

        // Then: conversion fails without exposing a result or mutating the source
        Assert.Throws<NonFiniteException>(Convert);
        Assert.Null(exposedResult);
        Assert.Equal(lateSourceBits, BitConverter.DoubleToUInt64Bits(sourceStorage[^1]));
        Assert.Equal(1.0D, sourceStorage[0]);
        Assert.Equal(2.0D, sourceStorage[1]);
    }
}
