using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Portable-SIMD gain-only RMSNorm backward arithmetic with repeatable reductions.</summary>
internal static class SimdRmsNormBackwardExecution
{
    internal static void Execute<TStorage>(
        ReadOnlyMemory<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlyMemory<TStorage> normalizationScale,
        ReadOnlyMemory<float> inverseRootMeanSquare,
        ReadOnlyMemory<TStorage> resultGradient,
        Memory<TStorage> inputGradient,
        Memory<float> normalizationScaleGradient,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireBackwardExtents(
            residualStream.Span,
            batchSize,
            width,
            normalizationScale.Span,
            inverseRootMeanSquare.Span,
            resultGradient.Span,
            inputGradient.Span,
            normalizationScaleGradient.Span
        );
        int degree = ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree);
        if (degree <= 1)
        {
            Execute(
                residualStream.Span,
                batchSize,
                width,
                normalizationScale.Span,
                inverseRootMeanSquare.Span,
                resultGradient.Span,
                inputGradient.Span,
                normalizationScaleGradient.Span
            );
            return;
        }

        ExecuteParallel(
            residualStream,
            batchSize,
            width,
            normalizationScale,
            inverseRootMeanSquare,
            resultGradient,
            inputGradient,
            normalizationScaleGradient,
            degree
        );
    }

    private static void ExecuteParallel<TStorage>(
        ReadOnlyMemory<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlyMemory<TStorage> normalizationScale,
        ReadOnlyMemory<float> inverseRootMeanSquare,
        ReadOnlyMemory<TStorage> resultGradient,
        Memory<TStorage> inputGradient,
        Memory<float> normalizationScaleGradient,
        int degree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEach(batchSize, degree, batch =>
        {
            int rowOffset = checked(batch * width);
            ReadOnlySpan<TStorage> residualRow = residualStream.Span.Slice(rowOffset, width);
            ReadOnlySpan<TStorage> gradientRow = resultGradient.Span.Slice(rowOffset, width);
            Span<TStorage> inputGradientRow = inputGradient.Span.Slice(rowOffset, width);
            float inverse = inverseRootMeanSquare.Span[batch];
            float projection = Projection(residualRow, normalizationScale.Span, gradientRow) / width;
            KernelGuard.RequireFinite(projection, "RMSNorm-backward projection");
            EvaluateBackwardInputRow(
                residualRow,
                normalizationScale.Span,
                gradientRow,
                inverse,
                projection,
                inputGradientRow
            );
        });
        int laneCount = SimdExecution.LaneCount;
        int vectorBlocks = (width + laneCount - 1) / laneCount;
        int columnWorkers = Math.Min(degree, vectorBlocks);
        ParallelRowExecution.ForEach(columnWorkers, columnWorkers, worker =>
        {
            int firstBlock = checked((int)((long)worker * vectorBlocks / columnWorkers));
            int endBlock = checked((int)((long)(worker + 1) * vectorBlocks / columnWorkers));
            int firstColumn = checked(firstBlock * laneCount);
            int endColumn = Math.Min(width, checked(endBlock * laneCount));
            AccumulateScaleGradientRange(
                residualStream.Span,
                resultGradient.Span,
                inverseRootMeanSquare.Span,
                batchSize,
                width,
                firstColumn,
                endColumn,
                normalizationScaleGradient.Span
            );
        });
    }

    internal static void Execute<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlySpan<TStorage> normalizationScale,
        ReadOnlySpan<float> inverseRootMeanSquare,
        ReadOnlySpan<TStorage> resultGradient,
        Span<TStorage> inputGradient,
        Span<float> normalizationScaleGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireBackwardExtents(
            residualStream,
            batchSize,
            width,
            normalizationScale,
            inverseRootMeanSquare,
            resultGradient,
            inputGradient,
            normalizationScaleGradient
        );
        for (int batch = 0; batch < batchSize; batch++)
        {
            int rowOffset = checked(batch * width);
            ReadOnlySpan<TStorage> residualRow = residualStream.Slice(rowOffset, width);
            ReadOnlySpan<TStorage> gradientRow = resultGradient.Slice(rowOffset, width);
            Span<TStorage> inputGradientRow = inputGradient.Slice(rowOffset, width);
            float inverse = inverseRootMeanSquare[batch];
            float projection = Projection(residualRow, normalizationScale, gradientRow) / width;
            KernelGuard.RequireFinite(projection, "RMSNorm-backward projection");
            EvaluateBackwardInputRow(
                residualRow,
                normalizationScale,
                gradientRow,
                inverse,
                projection,
                inputGradientRow
            );
        }

        AccumulateScaleGradientRange(
            residualStream,
            resultGradient,
            inverseRootMeanSquare,
            batchSize,
            width,
            0,
            width,
            normalizationScaleGradient
        );
    }

    private static float Projection<TStorage>(
        ReadOnlySpan<TStorage> residual,
        ReadOnlySpan<TStorage> scale,
        ReadOnlySpan<TStorage> gradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Gradient-dot terms use the same runtime-width grouping as the forward square sum.
        // Fixed width/order repeats itself; no equivalence to a narrower register is promised.
        SimdFloatVector sum = SimdFloatVector.Zero;
        int vectorEnd = residual.Length - (residual.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector scaledGradient =
                SimdFloatingStorage<TStorage>.LoadVector(gradient[index..])
                * SimdFloatingStorage<TStorage>.LoadVector(scale[index..]);
            sum += scaledGradient * SimdFloatingStorage<TStorage>.LoadVector(residual[index..]);
        }

        float result = SimdRmsNormExecution.FinishHorizontalReduction<TStorage>(sum, [], squareTail: false);
        for (; index < residual.Length; index++)
        {
            float scaledGradient =
                SimdFloatingStorage<TStorage>.Load(gradient[index]) * SimdFloatingStorage<TStorage>.Load(scale[index]);
            result += scaledGradient * SimdFloatingStorage<TStorage>.Load(residual[index]);
        }

        return result;
    }

    private static void EvaluateBackwardInputRow<TStorage>(
        ReadOnlySpan<TStorage> residual,
        ReadOnlySpan<TStorage> scale,
        ReadOnlySpan<TStorage> gradient,
        float inverse,
        float projection,
        Span<TStorage> inputGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float inverseCubed = inverse * inverse * inverse;
        int vectorEnd = residual.Length - (residual.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector residualVector = SimdFloatingStorage<TStorage>.LoadVector(residual[index..]);
            SimdFloatVector gradientVector = SimdFloatingStorage<TStorage>.LoadVector(gradient[index..]);
            SimdFloatVector scaledGradient = gradientVector * SimdFloatingStorage<TStorage>.LoadVector(scale[index..]);
            SimdFloatVector projectedResidual = residualVector * new SimdFloatVector(inverseCubed);
            projectedResidual *= new SimdFloatVector(projection);
            SimdFloatVector inputValue = (scaledGradient * new SimdFloatVector(inverse)) - projectedResidual;
            SimdFloatingStorage<TStorage>.StoreVector(inputValue, inputGradient[index..]);
        }

        for (; index < residual.Length; index++)
        {
            float scaledGradient =
                SimdFloatingStorage<TStorage>.Load(gradient[index]) * SimdFloatingStorage<TStorage>.Load(scale[index]);
            float projectedResidual = SimdFloatingStorage<TStorage>.Load(residual[index]) * inverseCubed;
            projectedResidual *= projection;
            SimdFloatingStorage<TStorage>.Store((scaledGradient * inverse) - projectedResidual, inputGradient, index);
        }
    }

    private static void AccumulateScaleGradientRange<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        ReadOnlySpan<TStorage> resultGradient,
        ReadOnlySpan<float> inverseRootMeanSquare,
        int batchSize,
        int width,
        int firstColumn,
        int endColumn,
        Span<float> scaleGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Preserves exact ascending batch order and SIMD vector lane alignment per column.
        int laneCount = SimdExecution.LaneCount;
        int spanLength = endColumn - firstColumn;
        int vectorEnd = firstColumn + spanLength - (spanLength % laneCount);
        for (int batch = 0; batch < batchSize; batch++)
        {
            int rowOffset = checked(batch * width);
            ReadOnlySpan<TStorage> residual = residualStream.Slice(rowOffset, width);
            ReadOnlySpan<TStorage> gradient = resultGradient.Slice(rowOffset, width);
            float inverse = inverseRootMeanSquare[batch];
            SimdFloatVector vectorInverse = new(inverse);
            int index = firstColumn;
            for (; index < vectorEnd; index += laneCount)
            {
                SimdFloatVector contribution =
                    SimdFloatingStorage<TStorage>.LoadVector(gradient[index..])
                    * SimdFloatingStorage<TStorage>.LoadVector(residual[index..]);
                contribution *= vectorInverse;
                SimdFloatVector accumulated = new SimdFloatVector(scaleGradient[index..]) + contribution;
                accumulated.CopyTo(scaleGradient[index..]);
            }

            for (; index < endColumn; index++)
            {
                float contribution =
                    SimdFloatingStorage<TStorage>.Load(gradient[index])
                    * SimdFloatingStorage<TStorage>.Load(residual[index]);
                scaleGradient[index] += contribution * inverse;
            }
        }
    }

    private static void RequireBackwardExtents<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlySpan<TStorage> normalizationScale,
        ReadOnlySpan<float> inverseRootMeanSquare,
        ReadOnlySpan<TStorage> resultGradient,
        ReadOnlySpan<TStorage> inputGradient,
        ReadOnlySpan<float> normalizationScaleGradient
    )
    {
        int matrixExtent = checked(batchSize * width);
        if (
            residualStream.Length != matrixExtent
            || normalizationScale.Length != width
            || inverseRootMeanSquare.Length != batchSize
            || resultGradient.Length != matrixExtent
            || inputGradient.Length != matrixExtent
            || normalizationScaleGradient.Length != width
        )
        {
            throw new ArgumentException("RMSNorm-backward storage does not match its dimensions.");
        }
    }
}
