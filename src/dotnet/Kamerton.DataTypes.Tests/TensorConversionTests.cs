using System;
using System.Linq;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Xunit;

namespace Kamerton.DataTypes.Tests;

/// <summary>Verifies descriptor-driven tensor conversion across every LAYOUT-001 view class.</summary>
public sealed class WhenATensorIsConverted
{
    private static readonly float[] ExpectedBinary32 = [1, 2, 3, 4, 5, 6];
    private static readonly int[] ExpectedBFloat16Bits = [0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0];

    /// <summary>Verifies both direct-RNE routes produce fresh canonical results.</summary>
    /// <param name="viewClassValue">The admitted source view class.</param>
    /// <param name="destinationDTypeValue">The selected destination dtype.</param>
    [Theory]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        (int)ElementDType.Binary32,
        Label = "contiguous_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.ContiguousZeroOffsetRowMajor,
        (int)ElementDType.BFloat16,
        Label = "contiguous_bf16"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        (int)ElementDType.Binary32,
        Label = "permuted_fp32"
    )]
    [InlineData(
        (int)TensorViewClass.TransposedOrPermutedZeroOffset,
        (int)ElementDType.BFloat16,
        Label = "permuted_bf16"
    )]
    [InlineData((int)TensorViewClass.OffsetContiguous, (int)ElementDType.Binary32, Label = "offset_fp32")]
    [InlineData((int)TensorViewClass.OffsetContiguous, (int)ElementDType.BFloat16, Label = "offset_bf16")]
    [InlineData((int)TensorViewClass.StridedNoncontiguous, (int)ElementDType.Binary32, Label = "strided_fp32")]
    [InlineData((int)TensorViewClass.StridedNoncontiguous, (int)ElementDType.BFloat16, Label = "strided_bf16")]
    public void ShouldReturnFreshCanonicalValuesWhenAdmittedViewIsConverted(
        int viewClassValue,
        int destinationDTypeValue
    )
    {
        // Given: One exact fp64 allocation and descriptor in the selected view class.
        TensorViewClass viewClass = (TensorViewClass)viewClassValue;
        ElementDType destinationDType = (ElementDType)destinationDTypeValue;
        SourceFixture source = CreateSource(viewClass);
        ulong[] sourceBits = Array.ConvertAll(source.Storage, BitConverter.DoubleToUInt64Bits);

        // When: The family facade traverses logical indices without materializing the source.
        DataTypeTensorConversionResult result = DataTypeOperations.ConvertTensor(
            source.Storage,
            source.Descriptor,
            destinationDType
        );

        // Then: Values, layout, ownership, and source independence match the frozen contracts.
        Assert.Equal(source.Descriptor.Shape, result.Descriptor.Shape);
        Assert.Equal(destinationDType, result.Descriptor.ElementDType);
        Assert.Equal(TensorViewClass.ContiguousZeroOffsetRowMajor, result.Descriptor.ViewClass);
        Assert.Equal(0UL, result.Descriptor.StorageOffsetElements);
        Assert.Equal(6UL, result.Descriptor.StorageExtentElements);
        Assert.NotEqual(source.Descriptor.StorageIdentity, result.Descriptor.StorageIdentity);
        Assert.Equal(sourceBits, Array.ConvertAll(source.Storage, BitConverter.DoubleToUInt64Bits));
        AssertValues(result, destinationDType);
        source.Storage[checked((int)source.Descriptor.StorageOffsetElements)] = 99.0D;
        Assert.Equal(1.0F, ReadFirst(result, destinationDType));
    }

    /// <summary>Verifies a late non-finite value cannot expose partial destination state.</summary>
    [Fact]
    public void ShouldExposeNoResultWhenLateSourceValueIsNonFinite()
    {
        // Given: A contiguous source whose last logical value is a NaN.
        double[] sourceStorage = [1.0D, 2.0D, double.NaN];
        TensorViewDescriptor descriptor = ContiguousDescriptor(sourceStorage, [3]);
        ulong[] sourceBits = Array.ConvertAll(sourceStorage, BitConverter.DoubleToUInt64Bits);
        DataTypeTensorConversionResult? exposed = null;

        // When: Tensor conversion reaches the invalid final element.
        void Convert()
        {
            exposed = DataTypeOperations.ConvertTensor(sourceStorage, descriptor, ElementDType.Binary32);
        }

        // Then: Strict refusal is atomic and leaves every source bit unchanged.
        Assert.Throws<NonFiniteException>(Convert);
        Assert.Null(exposed);
        Assert.Equal(sourceBits, Array.ConvertAll(sourceStorage, BitConverter.DoubleToUInt64Bits));
    }

    /// <summary>Verifies storage identity authenticates the complete borrowed allocation.</summary>
    [Fact]
    public void ShouldRejectBeforeAllocationWhenDescriptorNamesAnotherStorage()
    {
        // Given: Equal-length source arrays and a descriptor owned by only the first array.
        double[] descriptorOwner = [1.0D];
        double[] substitutedStorage = [1.0D];
        TensorViewDescriptor descriptor = ContiguousDescriptor(descriptorOwner, [1]);

        // When: Conversion is attempted with the substituted allocation.
        void Convert()
        {
            _ = DataTypeOperations.ConvertTensor(substitutedStorage, descriptor, ElementDType.Binary32);
        }

        // Then: Exact allocation authentication refuses before output allocation.
        DataTypeConversionException error = Assert.Throws<DataTypeConversionException>(Convert);
        Assert.Contains("exact complete fp64 allocation", error.Message, StringComparison.Ordinal);
    }

    private static SourceFixture CreateSource(TensorViewClass viewClass)
    {
        TensorShape shape = new([2, 3]);
        (double[] storage, ulong[] strides, ulong offset, byte[] axes, ulong[] steps) = viewClass switch
        {
            TensorViewClass.ContiguousZeroOffsetRowMajor => (
                (double[])[1, 2, 3, 4, 5, 6],
                (ulong[])[3, 1],
                0UL,
                (byte[])[0, 1],
                (ulong[])[1, 1]
            ),
            TensorViewClass.TransposedOrPermutedZeroOffset => (
                (double[])[1, 4, 2, 5, 3, 6],
                (ulong[])[1, 2],
                0UL,
                (byte[])[1, 0],
                (ulong[])[1, 1]
            ),
            TensorViewClass.OffsetContiguous => (
                (double[])[double.NaN, 1, 2, 3, 4, 5, 6],
                (ulong[])[3, 1],
                1UL,
                (byte[])[0, 1],
                (ulong[])[1, 1]
            ),
            TensorViewClass.StridedNoncontiguous => (
                (double[])[1, double.NaN, 2, double.NaN, 3, double.NaN, 4, double.NaN, 5, double.NaN, 6],
                (ulong[])[6, 2],
                0UL,
                (byte[])[0, 1],
                (ulong[])[2, 2]
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(viewClass)),
        };
        TensorViewDescriptor descriptor = new(
            shape,
            strides,
            offset,
            checked((ulong)storage.LongLength),
            StorageIdentity.ForOwner(storage),
            axes,
            new NormalizedLayoutTransform(axes, steps),
            ElementDType.Binary64
        );
        Assert.Equal(viewClass, descriptor.ViewClass);
        return new SourceFixture(storage, descriptor);
    }

    private static TensorViewDescriptor ContiguousDescriptor(double[] storage, ulong[] dimensions)
    {
        return TensorViewDescriptor.CreateContiguous(
            new TensorShape(dimensions),
            checked((ulong)storage.LongLength),
            StorageIdentity.ForOwner(storage),
            ElementDType.Binary64
        );
    }

    private static void AssertValues(DataTypeTensorConversionResult result, ElementDType destinationDType)
    {
        if (destinationDType == ElementDType.Binary32)
        {
            Assert.Equal(ExpectedBinary32, result.GetStorage<float>());
            return;
        }

        Assert.Equal(
            ExpectedBFloat16Bits,
            result.GetStorage<BFloat16>().Select(value => (int)BitConverter.BFloat16ToUInt16Bits(value))
        );
    }

    private static float ReadFirst(DataTypeTensorConversionResult result, ElementDType destinationDType)
    {
        return destinationDType == ElementDType.Binary32
            ? result.GetStorage<float>()[0]
            : (float)result.GetStorage<BFloat16>()[0];
    }

    private sealed record SourceFixture(double[] Storage, TensorViewDescriptor Descriptor);
}
