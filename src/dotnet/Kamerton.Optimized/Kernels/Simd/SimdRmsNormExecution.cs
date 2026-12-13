using System;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Portable-SIMD gain-only RMSNorm arithmetic with repeatable reductions.</summary>
/// <remarks>
/// Its row loops (<see cref="ForwardRow{TStorage}"/> and the row helpers it calls) normalize every residual
/// stream of a forward, so they are compiled optimized at their first call: with tiered compilation they stayed
/// unoptimized for seconds in a fresh process.
/// </remarks>
internal static class SimdRmsNormExecution
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Forward<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlySpan<TStorage> normalizationScale,
        float epsilon,
        Span<TStorage> normalized,
        Span<float> meanSquare,
        Span<float> inverseRootMeanSquare
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireForwardExtents(
            residualStream,
            batchSize,
            width,
            normalizationScale,
            normalized,
            meanSquare,
            inverseRootMeanSquare
        );
        for (int batch = 0; batch < batchSize; batch++)
        {
            ForwardRow(
                residualStream,
                batch,
                width,
                normalizationScale,
                epsilon,
                normalized,
                meanSquare,
                inverseRootMeanSquare
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Forward<TStorage>(
        ReadOnlyMemory<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlyMemory<TStorage> normalizationScale,
        float epsilon,
        Memory<TStorage> normalized,
        Memory<float> meanSquare,
        Memory<float> inverseRootMeanSquare,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        RequireForwardExtents(
            residualStream.Span,
            batchSize,
            width,
            normalizationScale.Span,
            normalized.Span,
            meanSquare.Span,
            inverseRootMeanSquare.Span
        );
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree) <= 1)
        {
            Forward(
                residualStream.Span,
                batchSize,
                width,
                normalizationScale.Span,
                epsilon,
                normalized.Span,
                meanSquare.Span,
                inverseRootMeanSquare.Span
            );
            return;
        }

        ForwardParallel(
            residualStream,
            batchSize,
            width,
            normalizationScale,
            epsilon,
            normalized,
            meanSquare,
            inverseRootMeanSquare,
            maximumDegree
        );
    }

    private static void ForwardParallel<TStorage>(
        ReadOnlyMemory<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlyMemory<TStorage> normalizationScale,
        float epsilon,
        Memory<TStorage> normalized,
        Memory<float> meanSquare,
        Memory<float> inverseRootMeanSquare,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            width,
            batch =>
                ForwardRow(
                    residualStream.Span,
                    batch,
                    width,
                    normalizationScale.Span,
                    epsilon,
                    normalized.Span,
                    meanSquare.Span,
                    inverseRootMeanSquare.Span
                ),
            maximumDegree
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ForwardRow<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        int batch,
        int width,
        ReadOnlySpan<TStorage> normalizationScale,
        float epsilon,
        Span<TStorage> normalized,
        Span<float> meanSquare,
        Span<float> inverseRootMeanSquare
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int rowOffset = checked(batch * width);
        ReadOnlySpan<TStorage> residualRow = residualStream.Slice(rowOffset, width);
        Span<TStorage> normalizedRow = normalized.Slice(rowOffset, width);
        // r = 1/sqrt(mean(x*x)+epsilon); y_i = (x_i*r)*scale_i.
        float squareSum = SquareSum(residualRow);
        float rowMeanSquare = squareSum / width;
        KernelGuard.RequireFinite(rowMeanSquare, "RMSNorm mean square");
        float rootArgument = rowMeanSquare + epsilon;
        KernelGuard.RequireFinite(rootArgument, "RMSNorm root argument");
        float inverse = 1.0F / MathF.Sqrt(rootArgument);
        KernelGuard.RequireFinite(inverse, "RMSNorm inverse root mean square");
        meanSquare[batch] = rowMeanSquare;
        inverseRootMeanSquare[batch] = inverse;
        NormalizeRow(residualRow, normalizationScale, inverse, normalizedRow);
    }

    internal static void Backward<TStorage>(
        ReadOnlyMemory<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlyMemory<TStorage> normalizationScale,
        ReadOnlyMemory<float> inverseRootMeanSquare,
        ReadOnlyMemory<TStorage> resultGradient,
        Memory<TStorage> inputGradient,
        Memory<float> normalizationScaleGradient,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage> =>
        SimdRmsNormBackwardExecution.Execute(
            residualStream,
            batchSize,
            width,
            normalizationScale,
            inverseRootMeanSquare,
            resultGradient,
            inputGradient,
            normalizationScaleGradient,
            maximumDegree
        );

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float SquareSum<TStorage>(ReadOnlySpan<TStorage> values)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        // Square terms accumulate in runtime-width lanes; FinishHorizontalReduction adds
        // those lanes ascending, then the tail. A different width changes association.
        SimdFloatVector sum = SimdFloatVector.Zero;
        int vectorEnd = values.Length - (values.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector value = SimdFloatingStorage<TStorage>.LoadVector(values[index..]);
            sum += value * value;
        }

        return FinishHorizontalReduction(sum, values[index..], squareTail: true);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float FinishHorizontalReduction<TStorage>(
        SimdFloatVector vectorSum,
        ReadOnlySpan<TStorage> tail,
        bool squareTail
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float result = vectorSum.AddLanesInOrder(0.0F);

        foreach (TStorage storedValue in tail)
        {
            float value = SimdFloatingStorage<TStorage>.Load(storedValue);
            result += squareTail ? value * value : value;
        }

        return result;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void NormalizeRow<TStorage>(
        ReadOnlySpan<TStorage> residual,
        ReadOnlySpan<TStorage> scale,
        float inverse,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (typeof(TStorage) == typeof(float))
        {
            Span<float> floatDestination = MemoryMarshal.Cast<TStorage, float>(destination);
            TensorPrimitives.Multiply(MemoryMarshal.Cast<TStorage, float>(residual), inverse, floatDestination);
            TensorPrimitives.Multiply(floatDestination, MemoryMarshal.Cast<TStorage, float>(scale), floatDestination);
            return;
        }

        SimdFloatVector vectorInverse = new(inverse);
        int vectorEnd = residual.Length - (residual.Length % SimdExecution.LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += SimdExecution.LaneCount)
        {
            SimdFloatVector normalized = SimdFloatingStorage<TStorage>.LoadVector(residual[index..]) * vectorInverse;
            normalized *= SimdFloatingStorage<TStorage>.LoadVector(scale[index..]);
            SimdFloatingStorage<TStorage>.StoreVector(normalized, destination[index..]);
        }

        for (; index < residual.Length; index++)
        {
            float normalized = SimdFloatingStorage<TStorage>.Load(residual[index]) * inverse;
            SimdFloatingStorage<TStorage>.Store(
                normalized * SimdFloatingStorage<TStorage>.Load(scale[index]),
                destination,
                index
            );
        }
    }

    internal static void RequireForwardExtents<TStorage>(
        ReadOnlySpan<TStorage> residualStream,
        int batchSize,
        int width,
        ReadOnlySpan<TStorage> normalizationScale,
        ReadOnlySpan<TStorage> normalized,
        ReadOnlySpan<float> meanSquare,
        ReadOnlySpan<float> inverseRootMeanSquare
    )
    {
        int matrixExtent = checked(batchSize * width);
        if (
            residualStream.Length != matrixExtent
            || normalizationScale.Length != width
            || normalized.Length != matrixExtent
            || meanSquare.Length != batchSize
            || inverseRootMeanSquare.Length != batchSize
        )
        {
            throw new ArgumentException("RMSNorm storage does not match its dimensions.");
        }
    }
}
