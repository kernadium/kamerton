using System;
using Kamerton.Contracts.Semantics;
using Kamerton.DataTypes;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Runner;
using Xunit;

namespace Kamerton.Educational.Tests.Tensor.Conversion;

internal sealed record BorrowedTensorConversionFixture(TensorView View, double[] Storage, double[] LogicalValues);

internal sealed record TensorConversionAuthorities(ConversionBinding Binding);

internal static class TensorConversionTestContext
{
    internal static BorrowedTensorConversionFixture CreateBorrowedView(TensorViewClass viewClass, int rank)
    {
        TensorShape shape = new(CreateDimensions(rank));
        ulong[] strides = CreateStrides(shape, viewClass);
        ulong storageOffset = viewClass == TensorViewClass.OffsetContiguous ? 1UL : 0UL;
        double[] storage = new double[StorageLength(shape, strides, storageOffset)];
        Array.Fill(storage, double.NaN);
        byte[] axisOrder = CreateAxisOrder(rank, viewClass);
        ulong[] transformSteps = CreateTransformSteps(rank, viewClass);
        TensorView view = TensorView.Admit(
            storage,
            shape,
            strides,
            storageOffset,
            checked((ulong)storage.LongLength),
            axisOrder,
            new NormalizedLayoutTransform(axisOrder, transformSteps),
            ElementDType.Binary64
        );
        double[] logicalValues = FillLogicalValues(view, storage);
        Assert.Equal(viewClass, view.ViewClass);
        return new BorrowedTensorConversionFixture(view, storage, logicalValues);
    }

    internal static TensorConversionAuthorities ResolveAuthorities(ElementDType destinationDType)
    {
        EducationalExecutionProfile profile = destinationDType switch
        {
            ElementDType.Binary32 => EducationalExecutionProfile.Fp32Diagnostic,
            ElementDType.BFloat16 => EducationalExecutionProfile.Bfloat16Conformance,
            _ => throw new ArgumentOutOfRangeException(nameof(destinationDType)),
        };
        ValidatedExecutionConfiguration execution = new(profile);
        DataTypeBindingCompositionRoot compositionRoot = DataTypeBindingCompositionRoot.CreateProduction(execution);
        DataTypeBindingResolution<ConversionBindingResult> resolution = compositionRoot.ResolveConfiguredConversion();
        Assert.Null(resolution.Refusal);
        ConversionBinding binding = Assert.IsType<ConversionBindingResult>(resolution.Value).Binding;
        return new TensorConversionAuthorities(binding);
    }

    internal static void AssertLogicalValues(
        TensorView destination,
        ElementDType destinationDType,
        double[] expectedValues
    )
    {
        Assert.Equal(destinationDType, destination.ElementDType);
        if (destinationDType == ElementDType.Binary32)
        {
            Assert.Equal(
                Array.ConvertAll(expectedValues, static value => (float)value),
                destination.GetReadOnlyStorage<float>().ToArray()
            );
            return;
        }

        ushort[] expectedBits = Array.ConvertAll(expectedValues, static value =>
            ScalarConversionArithmetic.ToBFloat16Bits(value)
        );
        ushort[] actualBits = Array.ConvertAll(
            destination.GetReadOnlyStorage<System.Numerics.BFloat16>().ToArray(),
            BitConverter.BFloat16ToUInt16Bits
        );
        Assert.Equal(expectedBits, actualBits);
    }

    private static ulong[] CreateDimensions(int rank)
    {
        if (rank is < 0 or > 8)
        {
            throw new ArgumentOutOfRangeException(nameof(rank));
        }

        ulong[] dimensions = new ulong[rank];
        Array.Fill(dimensions, 2UL);
        if (rank == 1)
        {
            dimensions[0] = 3;
        }
        else if (rank == 2)
        {
            dimensions[1] = 3;
        }

        return dimensions;
    }

    private static ulong[] CreateStrides(TensorShape shape, TensorViewClass viewClass)
    {
        ulong[] strides = CanonicalStrides(shape);
        if (viewClass == TensorViewClass.TransposedOrPermutedZeroOffset)
        {
            if (shape.Rank < 2)
            {
                throw new ArgumentException("A permuted fixture requires rank two or greater.");
            }

            int slowerAxis = shape.Rank - 2;
            int fasterAxis = shape.Rank - 1;
            strides[slowerAxis] = 1;
            strides[fasterAxis] = shape[slowerAxis];
        }
        else if (viewClass == TensorViewClass.StridedNoncontiguous)
        {
            for (int axis = 0; axis < strides.Length; axis++)
            {
                strides[axis] = checked(strides[axis] * 2);
            }
        }

        return strides;
    }

    private static ulong[] CanonicalStrides(TensorShape shape)
    {
        ulong[] strides = new ulong[shape.Rank];
        ulong nextStride = 1;
        for (int axis = shape.Rank - 1; axis >= 0; axis--)
        {
            strides[axis] = nextStride;
            nextStride = checked(nextStride * shape[axis]);
        }

        return strides;
    }

    private static byte[] CreateAxisOrder(int rank, TensorViewClass viewClass)
    {
        byte[] axes = new byte[rank];
        for (int axis = 0; axis < rank; axis++)
        {
            axes[axis] = checked((byte)axis);
        }

        if (viewClass == TensorViewClass.TransposedOrPermutedZeroOffset)
        {
            (axes[^2], axes[^1]) = (axes[^1], axes[^2]);
        }

        return axes;
    }

    private static ulong[] CreateTransformSteps(int rank, TensorViewClass viewClass)
    {
        ulong[] steps = new ulong[rank];
        Array.Fill(steps, viewClass == TensorViewClass.StridedNoncontiguous ? 2UL : 1UL);
        return steps;
    }

    private static int StorageLength(TensorShape shape, ulong[] strides, ulong storageOffset)
    {
        ulong maximumAddress = storageOffset;
        for (int axis = 0; axis < shape.Rank; axis++)
        {
            maximumAddress = checked(maximumAddress + checked((shape[axis] - 1) * strides[axis]));
        }

        return checked((int)checked(maximumAddress + 1));
    }

    private static double[] FillLogicalValues(TensorView view, double[] storage)
    {
        double[] logicalValues = new double[checked((int)view.Shape.ElementCount)];
        Span<ulong> logicalIndices = stackalloc ulong[view.Shape.Rank];
        logicalIndices.Clear();
        for (int logicalIndex = 0; logicalIndex < logicalValues.Length; logicalIndex++)
        {
            double value = logicalIndex + 1;
            logicalValues[logicalIndex] = value;
            storage[view.GetStorageIndex(logicalIndices)] = value;
            AdvanceLogicalIndices(logicalIndices, view.Shape);
        }

        return logicalValues;
    }

    private static void AdvanceLogicalIndices(Span<ulong> logicalIndices, TensorShape shape)
    {
        for (int axis = logicalIndices.Length - 1; axis >= 0; axis--)
        {
            logicalIndices[axis]++;
            if (logicalIndices[axis] < shape[axis])
            {
                return;
            }

            logicalIndices[axis] = 0;
        }
    }
}
