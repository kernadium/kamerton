using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.Conversion;

/// <summary>Verifies direct logical traversal and complete tensor-conversion results.</summary>
public sealed class WhenBorrowedTensorViewsAreConverted
{
    /// <summary>Verifies every view class and boundary rank through both admitted routes.</summary>
    /// <param name="sourceViewClassValue">The admitted source descriptor class.</param>
    /// <param name="rank">The logical tensor rank.</param>
    /// <param name="destinationDTypeValue">The route-bound destination dtype.</param>
    [Theory]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        0,
        (int)ElementDType.Binary32,
        Label = "rank0-contiguous-fp32"
    )]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        0,
        (int)ElementDType.BFloat16,
        Label = "rank0-contiguous-bf16"
    )]
    [InlineData((int)TensorViewClass.OffsetContiguous, 1, (int)ElementDType.Binary32, Label = "rank1-offset-fp32")]
    [InlineData((int)TensorViewClass.OffsetContiguous, 1, (int)ElementDType.BFloat16, Label = "rank1-offset-bf16")]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        2,
        (int)ElementDType.Binary32,
        Label = "rank2-transposed-fp32"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        2,
        (int)ElementDType.BFloat16,
        Label = "rank2-transposed-bf16"
    )]
    [InlineData((int)TensorViewClass.StridedNoncontiguous, 8, (int)ElementDType.Binary32, Label = "rank8-strided-fp32")]
    [InlineData((int)TensorViewClass.StridedNoncontiguous, 8, (int)ElementDType.BFloat16, Label = "rank8-strided-bf16")]
    public void ShouldReturnExactFreshDirectResultWhenViewClassAndRankAreAccepted(
        int sourceViewClassValue,
        int rank,
        int destinationDTypeValue
    )
    {
        // Given: a borrowed fp64 view and authority for the selected destination dtype
        TensorViewClass sourceViewClass = (TensorViewClass)sourceViewClassValue;
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;
        BorrowedTensorConversionFixture source = TensorConversionTestContext.CreateBorrowedView(sourceViewClass, rank);
        TensorConversionAuthorities authorities = TensorConversionTestContext.ResolveAuthorities(destinationDType);
        ulong[] sourceBits = Array.ConvertAll(source.Storage, BitConverter.DoubleToUInt64Bits);

        // When: the borrowed view is converted by logical traversal
        TensorConversionResult result = TensorConversion.ConvertTensor(source.View, authorities.Binding);

        // Then: a fresh contiguous result matches the route and leaves the source intact
        Assert.Same(source.View.Shape, result.Destination.Shape);
        Assert.NotEqual(source.View.StorageIdentity, result.Destination.StorageIdentity);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, result.Destination.ViewClass);
        Assert.Equal(authorities.Binding.CreateExecutedRouteDisclosure(), result.ExecutedRouteDisclosure);
        Assert.Empty(result.MaterializationRecords);
        TensorConversionTestContext.AssertLogicalValues(result.Destination, destinationDType, source.LogicalValues);
        Assert.Equal(sourceBits, Array.ConvertAll(source.Storage, BitConverter.DoubleToUInt64Bits));
    }
}
