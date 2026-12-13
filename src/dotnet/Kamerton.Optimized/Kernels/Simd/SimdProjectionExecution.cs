using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Portable-SIMD graph and affine projection primitives.</summary>
internal static partial class SimdProjectionExecution
{
    // Optimized at its first call: it computes every projection row of a forward, and tiered compilation kept it
    // unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ProjectWithBias<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> weight,
        int outputWidth,
        ReadOnlySpan<TStorage> bias,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        bool includeBias = !bias.IsEmpty;
        if (
            input.Length != checked(batchSize * inputWidth)
            || weight.Length != checked(outputWidth * inputWidth)
            || destination.Length != checked(batchSize * outputWidth)
            || (includeBias && bias.Length != outputWidth)
        )
        {
            throw new ArgumentException("Projection storage does not match its declared dimensions.");
        }

        if (SimdGemmRowBlockedExecution.ShouldUseBlockedForward(batchSize, inputWidth, outputWidth))
        {
            SimdGemmRowBlockedExecution.ExecuteSpanForward(
                input,
                batchSize,
                inputWidth,
                weight,
                outputWidth,
                bias,
                destination
            );
            return;
        }

        ProjectFeatureRange(input, batchSize, inputWidth, weight, outputWidth, bias, destination, 0, outputWidth);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void ProjectFeatureRange<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> weight,
        int outputWidth,
        ReadOnlySpan<TStorage> bias,
        Span<TStorage> destination,
        int firstFeature,
        int endFeature
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        bool includeBias = !bias.IsEmpty;
        int batch = 0;
        int batchTileEnd = batchSize - (batchSize % 4);
        for (; batch < batchTileEnd; batch += 4)
        {
            ProjectFourBatchRows(
                input,
                batch,
                inputWidth,
                weight,
                outputWidth,
                bias,
                includeBias,
                destination,
                firstFeature,
                endFeature
            );
        }

        for (; batch < batchSize; batch++)
        {
            ReadOnlySpan<TStorage> inputRow = input.Slice(checked(batch * inputWidth), inputWidth);
            int destinationOffset = checked(batch * outputWidth);
            for (int outputFeature = firstFeature; outputFeature < endFeature; outputFeature++)
            {
                ReadOnlySpan<TStorage> weightRow = weight.Slice(checked(outputFeature * inputWidth), inputWidth);
                float projected = SimdMatrixExecution.Dot(inputRow, weightRow);
                if (includeBias)
                {
                    projected += SimdFloatingStorage<TStorage>.Load(bias[outputFeature]);
                }

                SimdFloatingStorage<TStorage>.Store(projected, destination, destinationOffset + outputFeature);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ProjectFourBatchRows<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batch,
        int inputWidth,
        ReadOnlySpan<TStorage> weight,
        int outputWidth,
        ReadOnlySpan<TStorage> bias,
        bool includeBias,
        Span<TStorage> destination,
        int firstFeature,
        int endFeature
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ReadOnlySpan<TStorage> input0 = input.Slice(checked(batch * inputWidth), inputWidth);
        ReadOnlySpan<TStorage> input1 = input.Slice(checked((batch + 1) * inputWidth), inputWidth);
        ReadOnlySpan<TStorage> input2 = input.Slice(checked((batch + 2) * inputWidth), inputWidth);
        ReadOnlySpan<TStorage> input3 = input.Slice(checked((batch + 3) * inputWidth), inputWidth);
        int dest0 = checked(batch * outputWidth);
        int dest1 = checked((batch + 1) * outputWidth);
        int dest2 = checked((batch + 2) * outputWidth);
        int dest3 = checked((batch + 3) * outputWidth);
        for (int outputFeature = firstFeature; outputFeature < endFeature; outputFeature++)
        {
            ReadOnlySpan<TStorage> weightRow = weight.Slice(checked(outputFeature * inputWidth), inputWidth);
            SimdMatrixTiledExecution.Dot4(
                input0,
                input1,
                input2,
                input3,
                weightRow,
                out float p0,
                out float p1,
                out float p2,
                out float p3
            );
            if (includeBias)
            {
                float biasValue = SimdFloatingStorage<TStorage>.Load(bias[outputFeature]);
                p0 += biasValue;
                p1 += biasValue;
                p2 += biasValue;
                p3 += biasValue;
            }

            SimdFloatingStorage<TStorage>.Store(p0, destination, dest0 + outputFeature);
            SimdFloatingStorage<TStorage>.Store(p1, destination, dest1 + outputFeature);
            SimdFloatingStorage<TStorage>.Store(p2, destination, dest2 + outputFeature);
            SimdFloatingStorage<TStorage>.Store(p3, destination, dest3 + outputFeature);
        }
    }

    internal static void AccumulateDenseGradients<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        Span<float> weightGradient,
        Span<float> biasGradient
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdExecution.RequireAvailable();
        bool includeBias = !biasGradient.IsEmpty;
        RequireProjectionGradientExtents(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            weightGradient,
            biasGradient,
            includeBias
        );
        bool useFma = batchSize >= SimdGemmTileSizes.BlockedBatchThreshold;
        for (int outputFeature = 0; outputFeature < outputWidth; outputFeature++)
        {
            AccumulateGradientFeature(
                input,
                batchSize,
                inputWidth,
                resultGradient,
                outputWidth,
                weightGradient,
                biasGradient,
                outputFeature,
                overwrite: false,
                useFma: useFma
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateGradientFeature<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        Span<float> weightGradient,
        Span<float> biasGradient,
        int outputFeature,
        bool overwrite,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        SimdProjectionGradientTiling.AccumulateBiasGradient(
            resultGradient,
            batchSize,
            outputWidth,
            biasGradient,
            outputFeature,
            overwrite
        );

        // dW[o, i] accumulates strictly ascending in batch: direct non-FMA for batch < 8, exact FMA for batch >= 8.
        Span<float> weightRow = weightGradient.Slice(checked(outputFeature * inputWidth), inputWidth);
        int laneCount = SimdExecution.LaneCount;
        int quadWidth = laneCount * 4;
        int quadEnd = (inputWidth / quadWidth) * quadWidth;
        int col = 0;
        for (; col < quadEnd; col += quadWidth)
        {
            if (useFma)
            {
                SimdProjectionGradientTiling.AccumulateWeightQuad<TStorage, FusedMultiplyAddPolicy>(
                    input,
                    batchSize,
                    inputWidth,
                    resultGradient,
                    outputWidth,
                    weightRow,
                    outputFeature,
                    col,
                    laneCount,
                    overwrite
                );
            }
            else
            {
                SimdProjectionGradientTiling.AccumulateWeightQuad<TStorage, DirectMultiplyAddPolicy>(
                    input,
                    batchSize,
                    inputWidth,
                    resultGradient,
                    outputWidth,
                    weightRow,
                    outputFeature,
                    col,
                    laneCount,
                    overwrite
                );
            }
        }

        SimdProjectionGradientTiling.AccumulateWeightTail(
            input,
            batchSize,
            inputWidth,
            resultGradient,
            outputWidth,
            weightRow,
            outputFeature,
            col,
            laneCount,
            overwrite,
            useFma
        );
    }

    private static void RequireProjectionGradientExtents<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        ReadOnlySpan<float> weightGradient,
        ReadOnlySpan<float> biasGradient,
        bool includeBias
    )
    {
        if (
            input.Length != checked(batchSize * inputWidth)
            || resultGradient.Length != checked(batchSize * outputWidth)
            || weightGradient.Length != checked(outputWidth * inputWidth)
            || (includeBias && biasGradient.Length != outputWidth)
        )
        {
            throw new ArgumentException("Projection-gradient storage has invalid dimensions.");
        }
    }
}

/// <summary>Zero-cost compile-time multiply-add accumulation policy for register-tiled weight gradients.</summary>
internal interface ISimdMultiplyAddPolicy
{
    static abstract SimdFloatVector Combine(SimdFloatVector left, SimdFloatVector right, SimdFloatVector accumulator);
}

internal readonly struct DirectMultiplyAddPolicy : ISimdMultiplyAddPolicy
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector Combine(SimdFloatVector left, SimdFloatVector right, SimdFloatVector accumulator) =>
        accumulator + (left * right);
}

internal readonly struct FusedMultiplyAddPolicy : ISimdMultiplyAddPolicy
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static SimdFloatVector Combine(SimdFloatVector left, SimdFloatVector right, SimdFloatVector accumulator) =>
        SimdFloatVector.FusedMultiplyAdd(left, right, accumulator);
}

/// <summary>Register-tiled bias and four-vector weight-gradient accumulation helpers.</summary>
internal static class SimdProjectionGradientTiling
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateBiasGradient<TStorage>(
        ReadOnlySpan<TStorage> resultGradient,
        int batchSize,
        int outputWidth,
        Span<float> biasGradient,
        int outputFeature,
        bool overwrite
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (biasGradient.IsEmpty)
        {
            return;
        }

        float biasSum = overwrite ? 0.0F : biasGradient[outputFeature];
        for (int batch = 0; batch < batchSize; batch++)
        {
            biasSum += SimdFloatingStorage<TStorage>.Load(
                resultGradient[checked((batch * outputWidth) + outputFeature)]
            );
        }

        biasGradient[outputFeature] = biasSum;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWeightQuad<TStorage, TAccumulate>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        Span<float> weightRow,
        int outputFeature,
        int col,
        int laneCount,
        bool overwrite
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
        where TAccumulate : struct, ISimdMultiplyAddPolicy
    {
        int col1 = col + laneCount;
        int col2 = col + (laneCount * 2);
        int col3 = col + (laneCount * 3);
        SimdFloatVector acc0 = overwrite ? SimdFloatVector.Zero : new SimdFloatVector(weightRow[col..]);
        SimdFloatVector acc1 = overwrite ? SimdFloatVector.Zero : new SimdFloatVector(weightRow[col1..]);
        SimdFloatVector acc2 = overwrite ? SimdFloatVector.Zero : new SimdFloatVector(weightRow[col2..]);
        SimdFloatVector acc3 = overwrite ? SimdFloatVector.Zero : new SimdFloatVector(weightRow[col3..]);
        for (int batch = 0; batch < batchSize; batch++)
        {
            SimdFloatVector scale = new(
                SimdFloatingStorage<TStorage>.Load(resultGradient[checked((batch * outputWidth) + outputFeature)])
            );
            int inputOffset = checked(batch * inputWidth) + col;
            acc0 = TAccumulate.Combine(SimdFloatingStorage<TStorage>.LoadVector(input[inputOffset..]), scale, acc0);
            acc1 = TAccumulate.Combine(
                SimdFloatingStorage<TStorage>.LoadVector(input[(inputOffset + laneCount)..]),
                scale,
                acc1
            );
            acc2 = TAccumulate.Combine(
                SimdFloatingStorage<TStorage>.LoadVector(input[(inputOffset + (laneCount * 2))..]),
                scale,
                acc2
            );
            acc3 = TAccumulate.Combine(
                SimdFloatingStorage<TStorage>.LoadVector(input[(inputOffset + (laneCount * 3))..]),
                scale,
                acc3
            );
        }

        acc0.CopyTo(weightRow[col..]);
        acc1.CopyTo(weightRow[col1..]);
        acc2.CopyTo(weightRow[col2..]);
        acc3.CopyTo(weightRow[col3..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void AccumulateWeightTail<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> resultGradient,
        int outputWidth,
        Span<float> weightRow,
        int outputFeature,
        int startCol,
        int laneCount,
        bool overwrite,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int col = startCol;
        int vectorEnd = inputWidth - (inputWidth % laneCount);
        for (; col < vectorEnd; col += laneCount)
        {
            SimdFloatVector acc = overwrite ? SimdFloatVector.Zero : new SimdFloatVector(weightRow[col..]);
            for (int batch = 0; batch < batchSize; batch++)
            {
                SimdFloatVector scale = new(
                    SimdFloatingStorage<TStorage>.Load(resultGradient[checked((batch * outputWidth) + outputFeature)])
                );
                SimdFloatVector loaded = SimdFloatingStorage<TStorage>.LoadVector(
                    input[(checked(batch * inputWidth) + col)..]
                );
                acc = useFma ? SimdFloatVector.FusedMultiplyAdd(loaded, scale, acc) : acc + (loaded * scale);
            }

            acc.CopyTo(weightRow[col..]);
        }

        for (; col < inputWidth; col++)
        {
            float acc = overwrite ? 0.0F : weightRow[col];
            for (int batch = 0; batch < batchSize; batch++)
            {
                float scale = SimdFloatingStorage<TStorage>.Load(
                    resultGradient[checked((batch * outputWidth) + outputFeature)]
                );
                float loaded = SimdFloatingStorage<TStorage>.Load(input[checked((batch * inputWidth) + col)]);
                acc = useFma ? MathF.FusedMultiplyAdd(loaded, scale, acc) : acc + (loaded * scale);
            }

            weightRow[col] = acc;
        }
    }
}
