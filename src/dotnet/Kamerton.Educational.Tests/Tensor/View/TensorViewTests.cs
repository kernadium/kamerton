using System;
using System.Linq;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.View;

/// <summary>Verifies the sole tensor-view admission boundary and its closed identities.</summary>
public sealed class WhenTensorViewsAreAdmitted
{
    /// <summary>Verifies that the ordered LAYOUT-001 predicates select every closed class.</summary>
    [Fact]
    public void ShouldClassifyAllFourViewClassesWhenDescriptorsAreAdmitted()
    {
        // Given: Admitted descriptors representing each closed tensor-view class
        TensorView[] views =
        [
            View([0, 1, 2, 3, 4, 5], [2, 3], [3, 1], 0, [0, 1], [0, 1]),
            View([0, 1, 2, 3, 4, 5], [2, 3], [1, 2], 0, [1, 0], [1, 0]),
            View([99, 0, 1, 2, 3], [2, 2], [2, 1], 1, [0, 1], [0, 1]),
            View([0, 1, 99, 2, 3, 99], [2, 2], [3, 1], 0, [0, 1], [0, 1]),
        ];

        // When: Their ordered view classifications are read
        TensorViewClass[] classes = [.. views.Select(view => view.ViewClass)];

        // Then: All four LAYOUT-001 classes are selected exactly
        Assert.Equal(
            [
                TensorViewClass.ContiguousZeroOffsetRowMajor,
                TensorViewClass.TransposedOrPermutedZeroOffset,
                TensorViewClass.OffsetContiguous,
                TensorViewClass.StridedNoncontiguous,
            ],
            classes
        );
    }

    /// <summary>Verifies rank-zero canonical admission and generic scalar addressing.</summary>
    [Fact]
    public void ShouldAdmitOneCanonicalElementWhenShapeHasRankZero()
    {
        // Given: A one-element allocation and rank-zero tensor shape
        float[] storage = [3.0F];
        TensorShape shape = new([]);

        // When: The allocation is admitted as a contiguous binary32 view
        TensorView view = TensorView.AdmitContiguous(storage, shape, ElementDType.Binary32);

        // Then: The view exposes one canonically addressed scalar element
        Assert.Equal(0, view.Shape.Rank);
        Assert.Equal((ulong)1, view.Shape.ElementCount);
        Assert.Empty(view.StridesElements.ToArray());
        Assert.Empty(view.AxisOrder.ToArray());
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, view.ViewClass);
        Assert.Equal(3.0F, view.ReadValue<float>([]));
    }

    /// <summary>Verifies that admission binds the full allocation rather than a forged extent.</summary>
    [Theory]
    [InlineData(3UL, Label = "truncated-extent")]
    [InlineData(5UL, Label = "inflated-extent")]
    public void ShouldRejectWhenStorageExtentDoesNotNameTheExactAllocation(ulong extent)
    {
        // Given: A four-element allocation paired with a forged storage extent
        float[] storage = [1, 2, 3, 4];

        // When: Tensor-view admission validates the claimed extent
        DataTypeException error = Assert.Throws<DataTypeException>(() => AdmitSquare(storage, [2, 1], extent, [0, 1]));

        // Then: Admission rejects any extent other than the complete allocation
        Assert.Contains("exact complete admitted allocation", error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies closed dtype identities and the float-allocation route.</summary>
    [Fact]
    public void ShouldResolveOnlyClosedElementDTypeIdentitiesWhenDTypeIsRequested()
    {
        // Given: A closed binary64 dtype and an unknown dtype value
        ElementDType unknown = (ElementDType)int.MaxValue;

        // When: The binary64 contract identity is resolved
        string binary64Id = ElementDTypeContract.GetId(ElementDType.Binary64);

        // Then: Only closed dtype identities and matching storage routes are admitted
        Assert.Equal("fp64", binary64Id);
        Assert.NotEqual("f64", binary64Id);
        Assert.Throws<ArgumentOutOfRangeException>(() => ElementDTypeContract.GetId(unknown));
        Assert.Throws<DataTypeException>(() => AdmitSquare([1, 2, 3, 4], [2, 1], 4, [0, 1], ElementDType.Binary64));
    }

    /// <summary>Verifies that view-class identifiers are exhaustive contract mappings.</summary>
    [Fact]
    public void ShouldResolveOnlyClosedViewClassIdentitiesWhenClassIdIsRequested()
    {
        // Given: The exhaustive ordered tensor-view class identifiers
        string[] expected =
        [
            "contiguous_zero_offset_row_major",
            "transposed_or_permuted_zero_offset",
            "offset_contiguous",
            "strided_noncontiguous",
        ];

        // When: Every declared view class is mapped to its contract ID
        string[] actual = [.. Enum.GetValues<TensorViewClass>().Select(TensorViewClassContract.GetId)];

        // Then: The mappings match exactly and reject an unknown class
        Assert.Equal(expected, actual);
        Assert.Throws<ArgumentOutOfRangeException>(() => TensorViewClassContract.GetId((TensorViewClass)int.MaxValue));
    }

    /// <summary>Verifies that only the named admission behavior can invoke construction.</summary>
    [Fact]
    public void ShouldPreventConstructionBypassWhenFactoriesAreInspected()
    {
        // Given: All public and nonpublic TensorView constructors
        ConstructorInfo[] constructors = typeof(TensorView).GetConstructors(
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic
        );

        // When: Static nonpublic TensorView factories are enumerated
        MethodInfo[] factories =
        [
            .. typeof(TensorView)
                .GetMethods(BindingFlags.Static | BindingFlags.NonPublic)
                .Where(method => method.ReturnType == typeof(TensorView)),
        ];

        // Then: Construction is private and exposed only through admission factories
        Assert.Single(constructors);
        Assert.All(constructors, constructor => Assert.True(constructor.IsPrivate));
        Assert.Equal(
            [nameof(TensorView.Admit), nameof(TensorView.AdmitContiguous)],
            [.. factories.Select(method => method.Name).Order()]
        );
    }

    /// <summary>Verifies defensive copies of caller-owned descriptor metadata.</summary>
    [Fact]
    public void ShouldPreserveDescriptorWhenCallerMutatesAdmissionMetadata()
    {
        // Given: An admitted view built from caller-owned stride and axis arrays
        ulong[] strides = [2, 1];
        byte[] axes = [0, 1];
        TensorView view = AdmitSquare([1, 2, 3, 4], strides, 4, axes);

        // When: The caller mutates both metadata arrays after admission
        strides[0] = 1;
        axes[0] = 1;

        // Then: The admitted descriptor retains its copied metadata and class
        Assert.Equal([(ulong)2, 1], view.StridesElements.ToArray());
        Assert.Equal([(byte)0, 1], view.AxisOrder.ToArray());
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, view.ViewClass);
    }

    /// <summary>Verifies the generic read seam without rank-specific descriptor behavior.</summary>
    [Fact]
    public void ShouldValidateLogicalIndicesWhenReadingAnAdmittedStridedValue()
    {
        // Given: An admitted noncontiguous strided tensor view
        TensorView view = View([0, 1, 99, 2, 3, 99], [2, 2], [3, 1], 0, [0, 1], [0, 1]);

        // When: A valid logical index is read through the generic seam
        float value = view.ReadValue<float>([1, 1]);

        // Then: The read resolves correctly and invalid indices are rejected
        Assert.Equal(3.0F, value);
        Assert.Throws<DataTypeException>(() => view.ReadValue<float>([2, 0]));
        Assert.Throws<DataTypeException>(() => view.ReadValue<float>([0]));
    }

    /// <summary>Verifies rejection of zero and overlapping element strides.</summary>
    [Theory]
    [InlineData(0UL, 1UL, "positive", Label = "zero-stride")]
    [InlineData(1UL, 1UL, "nonoverlap", Label = "overlapping-strides")]
    public void ShouldRejectWhenStridesAreForbidden(ulong firstStride, ulong secondStride, string message)
    {
        // Given: A descriptor containing zero or overlapping element strides
        ulong[] strides = [firstStride, secondStride];

        // When: Tensor-view admission validates the strides
        DataTypeException error = Assert.Throws<DataTypeException>(() => AdmitSquare([1, 2, 3, 4], strides, 4, [0, 1]));

        // Then: Admission rejects the forbidden stride relation
        Assert.Contains(message, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies that axis order is both a permutation and stride-consistent.</summary>
    [Theory]
    [InlineData(0, 0, "exact permutation", Label = "duplicate-axis")]
    [InlineData(1, 0, "slowest-to-fastest", Label = "contradictory-order")]
    public void ShouldRejectWhenAxisOrderIsInvalid(byte firstAxis, byte secondAxis, string message)
    {
        // Given: An axis order that is duplicated or stride-inconsistent
        byte[] axisOrder = [firstAxis, secondAxis];

        // When: Tensor-view admission validates the axis order
        DataTypeException error = Assert.Throws<DataTypeException>(() =>
            AdmitSquare([1, 2, 3, 4], [2, 1], 4, axisOrder)
        );

        // Then: Admission rejects the invalid permutation or ordering
        Assert.Contains(message, error.Message, StringComparison.Ordinal);
    }

    /// <summary>Verifies checked rejection before an overflowing address can be consumed.</summary>
    [Fact]
    public void ShouldRejectWhenAddressExtentOverflows()
    {
        // Given: A finite allocation with an address-overflowing stride
        float[] storage = [1, 2, 3, 4];

        // When: Tensor-view admission computes the reachable extent
        DataTypeException error = Assert.Throws<DataTypeException>(() =>
            AdmitSquare(storage, [ulong.MaxValue, 1], 4, [0, 1])
        );

        // Then: Admission reports the checked address overflow
        Assert.IsType<OverflowException>(error.InnerException);
        Assert.Contains("overflows", error.Message, StringComparison.Ordinal);
    }

    private static TensorView AdmitSquare(
        float[] storage,
        ulong[] strides,
        ulong extent,
        byte[] axisOrder,
        ElementDType elementDType = ElementDType.Binary32
    )
    {
        return TensorView.Admit(
            storage,
            new TensorShape([2, 2]),
            strides,
            0,
            extent,
            axisOrder,
            new NormalizedLayoutTransform([0, 1], [1, 1]),
            elementDType
        );
    }

    private static TensorView View(
        float[] storage,
        ulong[] dimensions,
        ulong[] strides,
        ulong offset,
        byte[] axisOrder,
        byte[] transformAxes
    )
    {
        ulong[] steps = new ulong[dimensions.Length];
        Array.Fill(steps, 1UL);
        return TensorView.Admit(
            storage,
            new TensorShape(dimensions),
            strides,
            offset,
            checked((ulong)storage.LongLength),
            axisOrder,
            new NormalizedLayoutTransform(transformAxes, steps),
            ElementDType.Binary32
        );
    }
}
