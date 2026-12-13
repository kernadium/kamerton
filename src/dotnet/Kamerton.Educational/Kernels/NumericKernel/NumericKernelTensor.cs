using System;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.DataType;

namespace Kamerton.Educational.Kernels.NumericKernel;

/// <summary>Shared checked tensor mechanics for the monomorphic numerical kernels.</summary>
internal static class NumericKernelTensor
{
    internal static TStorage[] Allocate<TStorage>(ulong elementCount, string role)
        where TStorage : unmanaged
    {
        try
        {
            return new TStorage[checked((int)elementCount)];
        }
        catch (Exception error) when (error is OverflowException or OutOfMemoryException)
        {
            throw new OperatorException(
                OperatorException.ExtentOverflow,
                $"{role} extent cannot be represented by this engine.",
                error
            );
        }
    }

    internal static int Index2D(ulong row, ulong column, ulong columns)
    {
        try
        {
            return checked((int)checked(checked(row * columns) + column));
        }
        catch (OverflowException error)
        {
            throw new OperatorException(OperatorException.ExtentOverflow, "Tensor result index overflowed.", error);
        }
    }

    internal static void AdvanceLogicalIndex(TensorShape shape, Span<ulong> indices)
    {
        if (indices.Length != shape.Rank)
        {
            throw new ArgumentException("Logical index rank must equal tensor rank.", nameof(indices));
        }

        for (int axis = shape.Rank - 1; axis >= 0; axis--)
        {
            indices[axis]++;
            if (indices[axis] < shape[axis])
            {
                return;
            }

            indices[axis] = 0;
        }
    }

    internal static void RequireRank(TensorView view, int expectedRank, string role)
    {
        ArgumentNullException.ThrowIfNull(view);
        if (view.Shape.Rank != expectedRank)
        {
            throw new OperatorException(OperatorException.RankMismatch, $"{role} must have rank {expectedRank}.");
        }
    }

    internal static void RequireStorage<TStorage, TStorageSemantics>(TensorView view, string role)
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        ArgumentNullException.ThrowIfNull(view);
        if (view.ElementDType != TStorageSemantics.ElementDType)
        {
            throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                $"{role} storage must match the resolved execution profile."
            );
        }
    }

    internal static void RequireSameDimensions(TensorView left, TensorView right, string role)
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        if (!left.Shape.Equals(right.Shape))
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                $"{role} tensor shapes must be identical."
            );
        }
    }

    internal static void RequireMeanSquaredErrorInputs(TensorView prediction, TensorView target)
    {
        ArgumentNullException.ThrowIfNull(prediction);
        ArgumentNullException.ThrowIfNull(target);
        if (!prediction.Shape.Equals(target.Shape))
        {
            throw new OperatorException(
                OperatorException.ShapeMismatch,
                "Mean-squared-error prediction and target shapes must be identical."
            );
        }

        if (prediction.Shape.ElementCount == 0)
        {
            throw new OperatorException(
                OperatorException.EmptyShape,
                "Mean-squared-error inputs must contain at least one element."
            );
        }
    }

    internal static uint[] CaptureClassIndices(TensorView output, TensorView classIndex, string outputRole)
    {
        ReadOnlySpan<uint> classStorage = classIndex.GetReadOnlyStorage<uint>();
        uint[] validated = Allocate<uint>(classIndex.Shape.ElementCount, "Validated class indices");
        Span<ulong> index = stackalloc ulong[1];
        for (ulong row = 0; row < classIndex.Shape[0]; row++)
        {
            index[0] = row;
            uint value = classStorage[classIndex.GetStorageIndex(index)];
            if ((ulong)value >= output.Shape[1])
            {
                throw new OperatorException(
                    OperatorException.ClassIndexOutOfRange,
                    $"Every class index must be less than the {outputRole} output width."
                );
            }

            validated[checked((int)row)] = value;
        }

        return validated;
    }
}
