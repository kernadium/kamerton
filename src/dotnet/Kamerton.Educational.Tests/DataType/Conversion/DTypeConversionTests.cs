using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels;
using Xunit;

namespace Kamerton.Educational.Tests.DataType.Conversion;

/// <summary>Verifies explicit compute-storage conversion and fresh output ownership.</summary>
public sealed class WhenDTypeConversionExecutes
{
    /// <summary>Verifies every admitted source class through every admitted typed route.</summary>
    /// <param name="sourceViewClassValue">The admitted source descriptor class.</param>
    /// <param name="sourceDTypeValue">The admitted source element dtype.</param>
    /// <param name="destinationDTypeValue">The resolved destination element dtype.</param>
    [Theory]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        (int)ElementDType.Binary32,
        (int)ElementDType.Binary32,
        Label = "contiguous_fp32_to_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        (int)ElementDType.Binary32,
        (int)ElementDType.BFloat16,
        Label = "contiguous_fp32_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        (int)ElementDType.BFloat16,
        (int)ElementDType.BFloat16,
        Label = "contiguous_bf16_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        (int)ElementDType.Binary32,
        (int)ElementDType.Binary32,
        Label = "transposed_fp32_to_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        (int)ElementDType.Binary32,
        (int)ElementDType.BFloat16,
        Label = "transposed_fp32_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        (int)ElementDType.BFloat16,
        (int)ElementDType.BFloat16,
        Label = "transposed_bf16_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.OffsetContiguous,
        (int)ElementDType.Binary32,
        (int)ElementDType.Binary32,
        Label = "offset_fp32_to_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.OffsetContiguous,
        (int)ElementDType.Binary32,
        (int)ElementDType.BFloat16,
        Label = "offset_fp32_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.OffsetContiguous,
        (int)ElementDType.BFloat16,
        (int)ElementDType.BFloat16,
        Label = "offset_bf16_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.StridedNoncontiguous,
        (int)ElementDType.Binary32,
        (int)ElementDType.Binary32,
        Label = "strided_fp32_to_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.StridedNoncontiguous,
        (int)ElementDType.Binary32,
        (int)ElementDType.BFloat16,
        Label = "strided_fp32_to_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.StridedNoncontiguous,
        (int)ElementDType.BFloat16,
        (int)ElementDType.BFloat16,
        Label = "strided_bf16_to_bf16"
    )]
    public void ShouldReturnFreshCanonicalResultWhenEveryAdmittedViewAndRouteExecutes(
        int sourceViewClassValue,
        int sourceDTypeValue,
        int destinationDTypeValue
    )
    {
        // Given: An admitted typed source view and the matching closed execution profile.
        TensorViewClass sourceViewClass = (TensorViewClass)sourceViewClassValue;
        ElementDType sourceDType = (ElementDType)sourceDTypeValue;
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;
        DTypeConversionFixture fixture = DTypeConversionTestContext.CreateSourceFixture(sourceViewClass, sourceDType);
        ulong[] sourceBits = DTypeConversionTestContext.SnapshotStorageBits(fixture.View);
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.ExecutionForDestination(
            destinationDType
        );

        // When: Dtype conversion traverses the logical source view directly.
        TensorView result = DTypeConversion.Execute(fixture.View, execution);

        // Then: Exact logical values occupy fresh canonical storage and the source is unchanged.
        Assert.Equal(fixture.View.Shape.Dimensions.ToArray(), result.Shape.Dimensions.ToArray());
        Assert.Equal(destinationDType, result.ElementDType);
        Assert.NotEqual(fixture.View.StorageIdentity, result.StorageIdentity);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, result.ViewClass);
        Assert.Equal(0UL, result.StorageOffsetElements);
        Assert.Equal(result.Shape.ElementCount, result.StorageExtentElements);
        Assert.Equal([3UL, 1UL], result.StridesElements.ToArray());
        Assert.Equal(new byte[] { 0, 1 }, result.AxisOrder.ToArray());
        Assert.True(result.Transform.IsIdentity);
        DTypeConversionTestContext.AssertResultValues(result, destinationDType, fixture.LogicalValues);
        Assert.Equal(sourceBits, DTypeConversionTestContext.SnapshotStorageBits(fixture.View));
    }

    /// <summary>Verifies direct fp32-to-bf16 round-to-nearest-even conversion.</summary>
    [Fact]
    public void ShouldRoundFp32DirectlyWhenBfloat16UsesRoundToNearestEven()
    {
        // Given: Values immediately below and exactly on even and odd halfway boundaries.
        float belowHalf = BitConverter.UInt32BitsToSingle(0x3F80_7FFF);
        float evenHalf = BitConverter.UInt32BitsToSingle(0x3F80_8000);
        float oddHalf = BitConverter.UInt32BitsToSingle(0x3F81_8000);
        TensorView source = DTypeConversionTestContext.Binary32([belowHalf, evenHalf, oddHalf], [3]);
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.Execution(
            EducationalExecutionProfile.Bfloat16Conformance
        );

        // When: Explicit conversion resolves the bf16 conformance profile.
        TensorView result = DTypeConversion.Execute(source, execution);

        // Then: Direct round-to-nearest-even bits and fresh ownership are exact.
        Assert.Equal(
            [0x3F80, 0x3F80, 0x3F82],
            result
                .GetReadOnlyStorage<BFloat16>()
                .ToArray()
                .Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
        Assert.NotEqual(source.StorageIdentity, result.StorageIdentity);
    }

    /// <summary>Verifies unsupported destination selection wins before source-route inspection.</summary>
    [Fact]
    public void ShouldRefuseDestinationBeforeSourceWhenBothRoutesAreUnsupported()
    {
        // Given: An unsupported source dtype and an execution profile outside the closed set.
        TensorView source = TensorView.AdmitContiguous([double.NaN], new TensorShape([1]), ElementDType.Binary64);
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.Execution(
            (EducationalExecutionProfile)int.MaxValue
        );

        // When: Dtype conversion attempts to resolve both incompatible inputs.
        OperatorException error = Assert.Throws<OperatorException>(() => DTypeConversion.Execute(source, execution));

        // Then: Destination-route refusal occurs before the source is traversed or allocated.
        Assert.Equal(OperatorException.UnsupportedDestinationDType, error.Code);
    }

    /// <summary>Verifies the fp32 route does not silently upcast bfloat16 storage.</summary>
    [Fact]
    public void ShouldRefuseSourceWhenBfloat16CannotTargetFp32()
    {
        // Given: A bfloat16 source and the fp32 diagnostic destination profile.
        TensorView source = TensorView.AdmitContiguous(
            [BitConverter.UInt16BitsToBFloat16(0x3F80)],
            new TensorShape([1]),
            ElementDType.BFloat16
        );
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Explicit conversion attempts the unadmitted bfloat16-to-fp32 route.
        OperatorException error = Assert.Throws<OperatorException>(() => DTypeConversion.Execute(source, execution));

        // Then: The stable source-route refusal is returned without output.
        Assert.Equal(OperatorException.UnsupportedSourceDType, error.Code);
    }

    /// <summary>Verifies refusal before an unadmitted source dtype can publish output.</summary>
    [Fact]
    public void ShouldRefuseSourceWhenDTypeIsUnadmitted()
    {
        // Given: A binary64 source outside the closed engine input set.
        double[] storage = [1.0];
        TensorView source = TensorView.AdmitContiguous(storage, new TensorShape([1]), ElementDType.Binary64);
        ValidatedExecutionConfiguration execution = DTypeConversionTestContext.Execution(
            EducationalExecutionProfile.Fp32Diagnostic
        );

        // When: Explicit conversion attempts to resolve the unsupported source.
        OperatorException error = Assert.Throws<OperatorException>(() => DTypeConversion.Execute(source, execution));

        // Then: The stable source-dtype refusal is returned without output.
        Assert.Equal(OperatorException.UnsupportedSourceDType, error.Code);
    }
}
