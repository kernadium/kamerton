using System;
using System.Reflection;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels;
using Xunit;

namespace Kamerton.Optimized.Tests.Kernels;

/// <summary>Verifies the shared backend-free LAYOUT-001 descriptor value.</summary>
public sealed class TensorViewDescriptorTests
{
    /// <summary>Verifies transpose admission uses stable axis ordering for singleton stride ties.</summary>
    [Theory]
    [InlineData(3, 1, 0, Label = "column_vector")]
    [InlineData(1, 3, 1, Label = "row_vector")]
    [InlineData(1, 1, 0, Label = "single_element")]
    public void ShouldPreserveStorageWithoutMaterializationWhenSingletonMatrixIsTransposed(
        int rows,
        int columns,
        int slowestAxis
    )
    {
        // Given: One contiguous allocation with a singleton matrix dimension.
        float[] values = new float[rows * columns];
        Array.Fill(values, 3.0F);
        TensorViewBinding source = OptimizedKernelTestContext.ContiguousView(
            values,
            [checked((ulong)rows), checked((ulong)columns)]
        );

        // When: The engine creates the logical transpose used by projection receipts.
        TensorViewBinding transposed = source.TransposeRankTwo();
        TensorViewDescriptor descriptor = transposed.Descriptor;

        // Then: Shape, strides and transform transpose, but the underlying storage and extent remain identical.
        Assert.Equal(
            new ulong[] { checked((ulong)columns), checked((ulong)rows) },
            descriptor.Shape.Dimensions.ToArray()
        );
        Assert.Equal(new ulong[] { 1, checked((ulong)columns) }, descriptor.StridesElements.ToArray());
        Assert.Equal(
            new byte[] { checked((byte)slowestAxis), checked((byte)(1 - slowestAxis)) },
            descriptor.AxisOrder.ToArray()
        );
        Assert.Equal(new byte[] { 1, 0 }, descriptor.Transform.SourceAxisForLogicalAxis.ToArray());
        Assert.Equal(new ulong[] { 1, 1 }, descriptor.Transform.StepElements.ToArray());
        Assert.Equal(source.Descriptor.StorageIdentity, descriptor.StorageIdentity);
        Assert.Equal(source.Descriptor.StorageExtentElements, descriptor.StorageExtentElements);
        Assert.Equal(0UL, descriptor.StorageOffsetElements);
        Assert.Equal(source.Descriptor.ElementDType, descriptor.ElementDType);
        FieldInfo storage = typeof(TensorViewBinding).GetField(
            "storage",
            BindingFlags.Instance | BindingFlags.NonPublic
        )!;
        Assert.Same(storage.GetValue(source), storage.GetValue(transposed));
        Assert.All(values, value => Assert.Equal(3.0F, value));
    }

    /// <summary>Verifies each valid descriptor belongs to exactly one protected view class.</summary>
    [Theory]
    [InlineData(0, (int)TensorViewClass.ContiguousZeroOffsetRowMajor, Label = "contiguous")]
    [InlineData(1, (int)TensorViewClass.TransposedOrPermutedZeroOffset, Label = "transposed")]
    [InlineData(2, (int)TensorViewClass.OffsetContiguous, Label = "offset")]
    [InlineData(3, (int)TensorViewClass.StridedNoncontiguous, Label = "strided")]
    public void ShouldClassifyExactViewWhenDescriptorIsValid(int fixture, int expectedClass)
    {
        // Given: One complete descriptor from the four-class LAYOUT-001 partition.

        // When: Shared representation admission validates and classifies it.
        TensorViewDescriptor descriptor = CreateFixture(fixture);

        // Then: The exact protected class is selected without engine policy.
        Assert.Equal((TensorViewClass)expectedClass, descriptor.ViewClass);
        Assert.Equal(
            TensorViewClassContract.GetId((TensorViewClass)expectedClass),
            TensorViewClassContract.GetId(descriptor.ViewClass)
        );
    }

    /// <summary>Verifies constructor inputs cannot mutate the admitted descriptor value.</summary>
    [Fact]
    public void ShouldOwnDescriptorVectorsWhenCallerMutatesInputs()
    {
        // Given: Mutable vectors for a valid canonical descriptor.
        ulong[] strides = [2, 1];
        byte[] axes = [0, 1];
        byte[] sourceAxes = [0, 1];
        ulong[] steps = [1, 1];
        float[] owner = new float[4];

        // When: The descriptor is admitted and every caller vector is mutated.
        TensorViewDescriptor descriptor = new(
            new TensorShape([2, 2]),
            strides,
            0,
            4,
            StorageIdentity.ForOwner(owner),
            axes,
            new NormalizedLayoutTransform(sourceAxes, steps),
            ElementDType.Binary32
        );
        strides[0] = 99;
        axes[0] = 1;
        sourceAxes[0] = 1;
        steps[0] = 9;

        // Then: The shared value retains its original immutable fields.
        Assert.Equal(new ulong[] { 2, 1 }, descriptor.StridesElements.ToArray());
        Assert.Equal(new byte[] { 0, 1 }, descriptor.AxisOrder.ToArray());
        Assert.Equal(new byte[] { 0, 1 }, descriptor.Transform.SourceAxisForLogicalAxis.ToArray());
        Assert.Equal(new ulong[] { 1, 1 }, descriptor.Transform.StepElements.ToArray());
    }

    /// <summary>Verifies owner identity is stable for one allocation and distinct across allocations.</summary>
    [Fact]
    public void ShouldPreserveOpaqueAliasIdentityWhenOwnerIsTheSame()
    {
        // Given: Two separate allocations and two identity lookups for the first.
        float[] first = [1.0F];
        float[] second = [1.0F];

        // When: Process-local storage identities are resolved.
        StorageIdentity firstIdentity = StorageIdentity.ForOwner(first);
        StorageIdentity repeatedIdentity = StorageIdentity.ForOwner(first);
        StorageIdentity secondIdentity = StorageIdentity.ForOwner(second);

        // Then: Alias equality follows allocation ownership, never tensor values.
        Assert.Equal(firstIdentity, repeatedIdentity);
        Assert.NotEqual(firstIdentity, secondIdentity);
    }

    /// <summary>Verifies invalid adjacent descriptors fail representation admission.</summary>
    [Theory]
    [InlineData(0, Label = "rank_length")]
    [InlineData(1, Label = "zero_stride")]
    [InlineData(2, Label = "axis_order")]
    [InlineData(3, Label = "bounds")]
    [InlineData(4, Label = "overlap")]
    [InlineData(5, Label = "arithmetic_overflow")]
    public void ShouldRejectWhenDescriptorViolatesLayoutLaw(int mutation)
    {
        // Given: A mutation adjacent to a valid rank-two descriptor.

        // When: Shared descriptor admission validates it.
        void Admit()
        {
            _ = CreateInvalidFixture(mutation);
        }

        // Then: The invalid representation is rejected before any engine sees it.
        Assert.Throws<TensorViewDescriptorException>(Admit);
    }

    /// <summary>Verifies normalized transforms reject zero steps and nonpermutations.</summary>
    [Theory]
    [InlineData(0, Label = "duplicate_axis")]
    [InlineData(1, Label = "zero_step")]
    public void ShouldRejectWhenNormalizedTransformIsInvalid(int mutation)
    {
        // Given: One invalid transform-vector pair.
        byte[] sourceAxes = mutation == 0 ? [0, 0] : [0, 1];
        ulong[] steps = mutation == 1 ? [1, 0] : [1, 1];

        // When: The backend-free transform is constructed.
        void Admit()
        {
            _ = new NormalizedLayoutTransform(sourceAxes, steps);
        }

        // Then: No malformed transform can enter a descriptor.
        Assert.ThrowsAny<ArgumentException>(Admit);
    }

    private static TensorViewDescriptor CreateFixture(int fixture)
    {
        float[] owner = new float[fixture is 2 or 3 ? 5 : 6];
        StorageIdentity identity = StorageIdentity.ForOwner(owner);
        return fixture switch
        {
            0 => new TensorViewDescriptor(
                new TensorShape([2, 3]),
                [3, 1],
                0,
                6,
                identity,
                [0, 1],
                new NormalizedLayoutTransform([0, 1], [1, 1]),
                ElementDType.Binary32
            ),
            1 => new TensorViewDescriptor(
                new TensorShape([3, 2]),
                [1, 3],
                0,
                6,
                identity,
                [1, 0],
                new NormalizedLayoutTransform([1, 0], [1, 1]),
                ElementDType.Binary32
            ),
            2 => new TensorViewDescriptor(
                new TensorShape([2, 2]),
                [2, 1],
                1,
                5,
                identity,
                [0, 1],
                new NormalizedLayoutTransform([0, 1], [1, 1]),
                ElementDType.Binary32
            ),
            3 => new TensorViewDescriptor(
                new TensorShape([2, 2]),
                [3, 1],
                0,
                5,
                identity,
                [0, 1],
                new NormalizedLayoutTransform([0, 1], [1, 1]),
                ElementDType.Binary32
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(fixture)),
        };
    }

    private static TensorViewDescriptor CreateInvalidFixture(int mutation)
    {
        float[] owner = new float[4];
        StorageIdentity identity = StorageIdentity.ForOwner(owner);
        TensorShape shape = new([2, 2]);
        NormalizedLayoutTransform identityTransform = new([0, 1], [1, 1]);
        return mutation switch
        {
            0 => new TensorViewDescriptor(shape, [2], 0, 4, identity, [0, 1], identityTransform, ElementDType.Binary32),
            1 => new TensorViewDescriptor(
                shape,
                [2, 0],
                0,
                4,
                identity,
                [0, 1],
                identityTransform,
                ElementDType.Binary32
            ),
            2 => new TensorViewDescriptor(
                shape,
                [2, 1],
                0,
                4,
                identity,
                [1, 0],
                identityTransform,
                ElementDType.Binary32
            ),
            3 => new TensorViewDescriptor(
                shape,
                [2, 1],
                1,
                4,
                identity,
                [0, 1],
                identityTransform,
                ElementDType.Binary32
            ),
            4 => new TensorViewDescriptor(
                shape,
                [1, 1],
                0,
                4,
                identity,
                [0, 1],
                identityTransform,
                ElementDType.Binary32
            ),
            5 => new TensorViewDescriptor(
                shape,
                [ulong.MaxValue, 1],
                0,
                ulong.MaxValue,
                identity,
                [0, 1],
                identityTransform,
                ElementDType.Binary32
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };
    }
}
