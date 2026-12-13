using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Xunit;

namespace Kamerton.Educational.Tests.DataType.Conversion;

/// <summary>Builds authenticated dtype-conversion inputs and verifies their exact storage.</summary>
internal static class DTypeConversionTestContext
{
    internal static DTypeConversionFixture CreateSourceFixture(TensorViewClass viewClass, ElementDType sourceDType)
    {
        TensorShape shape = new([2, 3]);
        DTypeConversionLayout layout = CreateLayout(viewClass);
        return sourceDType switch
        {
            ElementDType.Binary32 => CreateBinary32Fixture(shape, layout),
            ElementDType.BFloat16 => CreateBFloat16Fixture(shape, layout),
            _ => throw new ArgumentOutOfRangeException(nameof(sourceDType)),
        };
    }

    internal static void AssertResultValues(TensorView result, ElementDType destinationDType, float[] logicalValues)
    {
        if (destinationDType == ElementDType.Binary32)
        {
            Assert.Equal(logicalValues, result.GetReadOnlyStorage<float>().ToArray());
            return;
        }

        Assert.Equal(
            new ushort[] { 0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0 },
            Array.ConvertAll(result.GetReadOnlyStorage<BFloat16>().ToArray(), BitConverter.BFloat16ToUInt16Bits)
        );
    }

    internal static ulong[] SnapshotStorageBits(TensorView source)
    {
        return source.ElementDType switch
        {
            ElementDType.Binary32 => Array.ConvertAll(source.GetReadOnlyStorage<float>().ToArray(), static value =>
                (ulong)BitConverter.SingleToUInt32Bits(value)
            ),
            ElementDType.BFloat16 => Array.ConvertAll(source.GetReadOnlyStorage<BFloat16>().ToArray(), static value =>
                (ulong)BitConverter.BFloat16ToUInt16Bits(value)
            ),
            _ => throw new ArgumentOutOfRangeException(nameof(source)),
        };
    }

    internal static TensorView CreateLateFailureSource(ElementDType sourceDType, ulong lateSourceBits)
    {
        TensorShape shape = new([3]);
        if (sourceDType == ElementDType.Binary32)
        {
            float[] storage = [1.0F, 2.0F, BitConverter.UInt32BitsToSingle(checked((uint)lateSourceBits))];
            return TensorView.AdmitContiguous(storage, shape, sourceDType);
        }

        if (sourceDType == ElementDType.BFloat16)
        {
            BFloat16[] storage =
            [
                BitConverter.UInt16BitsToBFloat16(0x3F80),
                BitConverter.UInt16BitsToBFloat16(0x4000),
                BitConverter.UInt16BitsToBFloat16(checked((ushort)lateSourceBits)),
            ];
            return TensorView.AdmitContiguous(storage, shape, sourceDType);
        }

        throw new ArgumentOutOfRangeException(nameof(sourceDType));
    }

    internal static TensorView Binary32(float[] values, ulong[] dimensions)
    {
        return TensorView.AdmitContiguous(values, new TensorShape(dimensions), ElementDType.Binary32);
    }

    internal static ValidatedExecutionConfiguration ExecutionForDestination(ElementDType destinationDType)
    {
        return Execution(
            destinationDType switch
            {
                ElementDType.Binary32 => EducationalExecutionProfile.Fp32Diagnostic,
                ElementDType.BFloat16 => EducationalExecutionProfile.Bfloat16Conformance,
                _ => throw new ArgumentOutOfRangeException(nameof(destinationDType)),
            }
        );
    }

    internal static ValidatedExecutionConfiguration Execution(EducationalExecutionProfile profile)
    {
        return new ValidatedExecutionConfiguration(profile);
    }

    private static DTypeConversionFixture CreateBinary32Fixture(TensorShape shape, DTypeConversionLayout layout)
    {
        float[] storage = new float[layout.StorageLength];
        Array.Fill(storage, BitConverter.UInt32BitsToSingle(0x7FC0_0001));
        TensorView source = AdmitSource(storage, shape, layout, ElementDType.Binary32);
        float[] logicalValues = [1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F];
        FillBinary32LogicalValues(source, storage, logicalValues);
        Assert.Equal(layout.ViewClass, source.ViewClass);
        return new DTypeConversionFixture(source, logicalValues);
    }

    private static DTypeConversionFixture CreateBFloat16Fixture(TensorShape shape, DTypeConversionLayout layout)
    {
        BFloat16[] storage = new BFloat16[layout.StorageLength];
        Array.Fill(storage, BitConverter.UInt16BitsToBFloat16(0x7FC1));
        TensorView source = AdmitSource(storage, shape, layout, ElementDType.BFloat16);
        ushort[] logicalBits = [0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0];
        FillBFloat16LogicalValues(source, storage, logicalBits);
        Assert.Equal(layout.ViewClass, source.ViewClass);
        return new DTypeConversionFixture(source, [1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F]);
    }

    private static TensorView AdmitSource<TElement>(
        TElement[] storage,
        TensorShape shape,
        DTypeConversionLayout layout,
        ElementDType sourceDType
    )
        where TElement : unmanaged
    {
        return TensorView.Admit(
            storage,
            shape,
            layout.Strides,
            layout.StorageOffset,
            checked((ulong)storage.LongLength),
            layout.AxisOrder,
            new NormalizedLayoutTransform(layout.AxisOrder, layout.TransformSteps),
            sourceDType
        );
    }

    private static DTypeConversionLayout CreateLayout(TensorViewClass viewClass)
    {
        return viewClass switch
        {
            TensorViewClass.ContiguousZeroOffsetRowMajor => new DTypeConversionLayout(
                viewClass,
                [3, 1],
                0,
                [0, 1],
                [1, 1],
                6
            ),
            TensorViewClass.TransposedOrPermutedZeroOffset => new DTypeConversionLayout(
                viewClass,
                [1, 2],
                0,
                [1, 0],
                [1, 1],
                6
            ),
            TensorViewClass.OffsetContiguous => new DTypeConversionLayout(viewClass, [3, 1], 1, [0, 1], [1, 1], 7),
            TensorViewClass.StridedNoncontiguous => new DTypeConversionLayout(viewClass, [6, 2], 0, [0, 1], [2, 2], 11),
            _ => throw new ArgumentOutOfRangeException(nameof(viewClass)),
        };
    }

    private static void FillBinary32LogicalValues(TensorView source, float[] storage, float[] logicalValues)
    {
        Span<ulong> indices = stackalloc ulong[2];
        for (int logicalIndex = 0; logicalIndex < logicalValues.Length; logicalIndex++)
        {
            indices[0] = checked((ulong)(logicalIndex / 3));
            indices[1] = checked((ulong)(logicalIndex % 3));
            storage[source.GetStorageIndex(indices)] = logicalValues[logicalIndex];
        }
    }

    private static void FillBFloat16LogicalValues(TensorView source, BFloat16[] storage, ushort[] logicalBits)
    {
        Span<ulong> indices = stackalloc ulong[2];
        for (int logicalIndex = 0; logicalIndex < logicalBits.Length; logicalIndex++)
        {
            indices[0] = checked((ulong)(logicalIndex / 3));
            indices[1] = checked((ulong)(logicalIndex % 3));
            storage[source.GetStorageIndex(indices)] = BitConverter.UInt16BitsToBFloat16(logicalBits[logicalIndex]);
        }
    }

    private sealed record DTypeConversionLayout(
        TensorViewClass ViewClass,
        ulong[] Strides,
        ulong StorageOffset,
        byte[] AxisOrder,
        ulong[] TransformSteps,
        int StorageLength
    );
}

/// <summary>Pairs an admitted source view with its logical value sequence.</summary>
internal sealed record DTypeConversionFixture(TensorView View, float[] LogicalValues);
