using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Educational.Tests.DataType.Conversion;

/// <summary>Verifies atomic refusal when dtype conversion fails after valid earlier elements.</summary>
public sealed class WhenDTypeConversionFailsLate
{
    /// <summary>Verifies strict late failures expose no partial dtype-conversion result.</summary>
    /// <param name="sourceDTypeValue">The source storage dtype.</param>
    /// <param name="lateSourceBits">The final source element bits.</param>
    /// <param name="destinationDTypeValue">The resolved destination dtype.</param>
    [Theory]
    [InlineData(
        (int)ElementDType.Binary32,
        0x0000_0000_7FC0_0001UL,
        (int)ElementDType.Binary32,
        Label = "fp32_to_fp32_late_nan"
    )]
    [InlineData(
        (int)ElementDType.Binary32,
        0x0000_0000_7F80_0000UL,
        (int)ElementDType.BFloat16,
        Label = "fp32_to_bf16_late_infinity"
    )]
    [InlineData(
        (int)ElementDType.Binary32,
        0x0000_0000_7F7F_FFFFUL,
        (int)ElementDType.BFloat16,
        Label = "fp32_to_bf16_late_finite_overflow"
    )]
    [InlineData(
        (int)ElementDType.BFloat16,
        0x0000_0000_0000_7FC1UL,
        (int)ElementDType.BFloat16,
        Label = "bf16_to_bf16_late_nan"
    )]
    public void ShouldExposeNoPartialResultWhenLateElementIsNonFiniteOrOverflows(
        int sourceDTypeValue,
        ulong lateSourceBits,
        int destinationDTypeValue
    )
    {
        // Given: A three-element source whose final value requires strict refusal.
        ElementDType sourceDType = (ElementDType)sourceDTypeValue;
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;
        TensorView source = DTypeConversionTestContext.CreateLateFailureSource(sourceDType, lateSourceBits);
        ulong[] sourceBits = DTypeConversionTestContext.SnapshotStorageBits(source);
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.ExecutionForDestination(
            destinationDType
        );
        TensorView? exposedResult = null;

        // When: Dtype conversion reaches the late invalid value.
        void Convert()
        {
            exposedResult = DTypeConversion.Execute(source, execution);
        }

        // Then: Strict refusal exposes no partial output and leaves source bits unchanged.
        Assert.Throws<NonFiniteException>(Convert);
        Assert.Null(exposedResult);
        Assert.Equal(sourceBits, DTypeConversionTestContext.SnapshotStorageBits(source));
    }
}
