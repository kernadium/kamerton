using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

/// <summary>Verifies read-only rank-two TensorView transformations.</summary>
public sealed class WhenTensorViewIsTransposed
{
    /// <summary>Verifies logical axes change while the authenticated storage identity is retained.</summary>
    [Fact]
    public void ShouldTransposeLogicalValuesWhenSourceIsContiguous()
    {
        // Given: A contiguous two-by-three TensorView.
        TensorView source = TensorView.AdmitContiguous(
            [1F, 2F, 3F, 4F, 5F, 6F],
            new TensorShape([2, 3]),
            ElementDType.Binary32
        );

        // When: The view creates a read-only logical transpose.
        TensorView transposed = source.TransposeRankTwo();

        // Then: Shape, addressing, classification, and shared storage identity are exact.
        Assert.Equal([(ulong)3, 2], transposed.Shape.Dimensions.ToArray());
        Assert.Equal([(ulong)1, 3], transposed.StridesElements.ToArray());
        Assert.Equal(source.StorageIdentity, transposed.StorageIdentity);
        Assert.Equal(TensorViewClass.TransposedOrPermutedZeroOffset, transposed.ViewClass);
        Assert.Equal(4F, transposed.ReadValue<float>([(ulong)0, 1]));
        Assert.Equal(3F, transposed.ReadValue<float>([(ulong)2, 0]));
    }

    /// <summary>Verifies transformation composition over an existing offset strided view.</summary>
    [Fact]
    public void ShouldPreserveOffsetAndTransformWhenSourceIsStrided()
    {
        // Given: A valid offset strided two-by-two view over a larger allocation.
        TensorView source = TensorView.Admit(
            [99F, 1F, 2F, 99F, 3F, 4F],
            new TensorShape([2, 2]),
            [(ulong)3, 1],
            1,
            6,
            [0, 1],
            new NormalizedLayoutTransform([0, 1], [(ulong)1, 1]),
            ElementDType.Binary32
        );

        // When: The view composes a transpose over its existing transformation.
        TensorView transposed = source.TransposeRankTwo();

        // Then: The new view retains the exact allocation and addresses transposed values.
        Assert.Equal((ulong)1, transposed.StorageOffsetElements);
        Assert.Equal((ulong)6, transposed.StorageExtentElements);
        Assert.Equal(source.StorageIdentity, transposed.StorageIdentity);
        Assert.Equal([(ulong)1, 3], transposed.StridesElements.ToArray());
        Assert.Equal(3F, transposed.ReadValue<float>([(ulong)0, 1]));
        Assert.Equal(2F, transposed.ReadValue<float>([(ulong)1, 0]));
    }

    /// <summary>Verifies rank mismatch cannot be silently interpreted as a matrix transpose.</summary>
    [Fact]
    public void ShouldRejectWhenSourceRankIsNotTwo()
    {
        // Given: A valid rank-one TensorView.
        TensorView source = TensorView.AdmitContiguous([1F, 2F], new TensorShape([2]), ElementDType.Binary32);

        // When: A matrix transpose is requested.
        void Transpose()
        {
            _ = source.TransposeRankTwo();
        }

        // Then: The unsupported interpretation is rejected.
        Assert.Throws<DataTypeException>(Transpose);
    }
}
