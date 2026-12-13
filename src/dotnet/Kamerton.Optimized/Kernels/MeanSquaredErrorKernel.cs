using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>SIMD mean-squared-error forward and prediction-gradient operations.</summary>
internal static class MeanSquaredErrorKernel
{
    internal static FloatTensor Forward<TStorage>(FloatTensor<TStorage> prediction, FloatTensor<TStorage> target)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireOperands(prediction, target);
        float loss = SimdExecution.MeanSquaredError(prediction.Values, target.Values);
        KernelGuard.RequireFinite(loss, "Mean-squared-error loss");
        return FloatTensor.Scalar(loss);
    }

    internal static FloatTensor<TStorage> Backward<TStorage>(
        FloatTensor<TStorage> prediction,
        FloatTensor<TStorage> target,
        FloatTensor lossGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireOperands(prediction, target);
        KernelGuard.RequireRank(lossGradient, 0, "Mean-squared-error loss gradient");
        KernelGuard.RequireFinite(lossGradient, "Mean-squared-error loss gradient");
        TStorage[] output = FloatTensor<TStorage>.Allocate(prediction.Shape, "Mean-squared-error prediction gradient");
        float upstream = lossGradient.Values[0];
        int totalElements = checked((int)prediction.Shape.ElementCount);
        if (prediction.Shape.Rank >= 2)
        {
            int rowCount = checked((int)prediction.Shape[0]);
            int rowWidth = rowCount == 0 ? 0 : checked(totalElements / rowCount);
            if (ParallelRowExecution.EffectiveElementwiseDegree(rowCount, rowWidth, maximumDegree) > 1)
            {
                BackwardParallel(
                    prediction.BorrowMemory(),
                    target.BorrowMemory(),
                    output,
                    rowCount,
                    rowWidth,
                    upstream,
                    totalElements,
                    maximumDegree
                );
                return FloatTensor<TStorage>.TakeOwnership(
                    output,
                    prediction.Shape,
                    "Mean-squared-error prediction gradient"
                );
            }
        }
        SimdExecution.MeanSquaredErrorGradient(prediction.Values, target.Values, upstream, output, totalElements);
        return FloatTensor<TStorage>.TakeOwnership(output, prediction.Shape, "Mean-squared-error prediction gradient");
    }

    private static void BackwardParallel<TStorage>(
        ReadOnlyMemory<TStorage> predictionMemory,
        ReadOnlyMemory<TStorage> targetMemory,
        TStorage[] output,
        int rowCount,
        int rowWidth,
        float upstream,
        int totalElements,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            rowCount,
            rowWidth,
            row =>
            {
                int offset = checked(row * rowWidth);
                SimdExecution.MeanSquaredErrorGradient(
                    predictionMemory.Span.Slice(offset, rowWidth),
                    targetMemory.Span.Slice(offset, rowWidth),
                    upstream,
                    output.AsSpan(offset, rowWidth),
                    totalElements
                );
            },
            maximumDegree
        );
    }

    private static void RequireOperands<TStorage>(FloatTensor<TStorage> prediction, FloatTensor<TStorage> target)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireSameShape(prediction, target, "Mean-squared-error");
        KernelGuard.RequireNonempty(prediction, "Mean-squared-error prediction");
        KernelGuard.RequireFinite(prediction, "Mean-squared-error prediction");
        KernelGuard.RequireFinite(target, "Mean-squared-error target");
    }
}
