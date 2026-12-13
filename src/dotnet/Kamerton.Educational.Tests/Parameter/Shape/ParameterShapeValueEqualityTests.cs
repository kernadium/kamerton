using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Contracts.V1.Configuration;
using Xunit;

namespace Kamerton.Educational.Tests.Parameter.Shape;

/// <summary>Verifies structural identity for parameter shapes and descriptors.</summary>
public sealed class WhenParameterShapeValuesAreCompared
{
    /// <summary>Verifies separately captured dimension arrays compare structurally.</summary>
    [Fact]
    public void ShouldCompareShapesEqualWhenDimensionsMatch()
    {
        // Given: Two shapes captured from independent arrays with the same dimensions.
        TensorShape left = new([2, 3]);
        TensorShape right = new([2, 3]);

        // When: Their structural values are compared.
        bool equal = left.Equals(right);

        // Then: Equality and hashing identify the same shape value.
        Assert.True(equal);
        Assert.True(left == right);
        Assert.False(left != right);
        Assert.Equal(left.GetHashCode(), right.GetHashCode());
    }

    /// <summary>Verifies dimension order participates in shape identity.</summary>
    [Fact]
    public void ShouldCompareShapesUnequalWhenDimensionOrderDiffers()
    {
        // Given: Two rank-two shapes with reversed dimensions.
        TensorShape left = new([2, 3]);
        TensorShape right = new([3, 2]);

        // When: Their structural values are compared.
        bool equal = left.Equals(right);

        // Then: The different dimension order remains distinct.
        Assert.False(equal);
        Assert.False(left == right);
        Assert.True(left != right);
    }

    /// <summary>Verifies shape operators retain ordinary nullable-reference semantics.</summary>
    [Fact]
    public void ShouldCompareNullShapesWithoutDereferencingWhenEitherOperandIsNull()
    {
        // Given: One absent shape and one concrete shape.
        TensorShape? absent = null;
        TensorShape present = new([2, 3]);

        // When: Both equality operators compare null and non-null operands.
        bool twoNullsAreEqual = absent == null;
        bool nullAndValueAreEqual = absent == present;

        // Then: Null equality is symmetric and never invokes an instance member on null.
        Assert.True(twoNullsAreEqual);
        Assert.False(nullAndValueAreEqual);
        Assert.True(present != absent);
    }

    /// <summary>Verifies descriptor equality composes structural name and shape values.</summary>
    [Fact]
    public void ShouldCompareDescriptorsEqualWhenAllMetadataMatches()
    {
        // Given: Independently constructed descriptors with identical metadata.
        ParameterShapeDescriptor left = CreateDescriptor([2, 3]);
        ParameterShapeDescriptor right = CreateDescriptor([2, 3]);

        // When: The descriptor records are compared.
        bool equal = left == right;

        // Then: All five descriptor fields compose one value identity.
        Assert.True(equal);
        Assert.Equal(left.GetHashCode(), right.GetHashCode());
    }

    private static ParameterShapeDescriptor CreateDescriptor(ReadOnlySpan<ulong> dimensions)
    {
        return new ParameterShapeDescriptor(
            new ParameterName("input_projection.weight"),
            new TensorShape(dimensions),
            ParameterKind.MatrixWeight,
            GraphParameterRole.InputProjectionWeight,
            blockOrdinal: null
        );
    }
}
