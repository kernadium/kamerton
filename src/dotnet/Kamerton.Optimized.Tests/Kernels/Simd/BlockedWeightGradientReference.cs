using System;
using System.Numerics;
using Kamerton.DataTypes;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Tests.Kernels.Simd;

/// <summary>Exact scalar ascending-batch reference and patterned fixture builders for blocked GEMM tests.</summary>
internal static class BlockedWeightGradientReference
{
    internal static (uint[] ExpectedW, uint[] ActualW, uint[] ExpectedB, uint[] ActualB) RunComparison<TStorage>(
        int batchSize,
        int outputWidth,
        int inputWidth,
        bool overwrite,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] input = CreateStorage<TStorage>(batchSize * inputWidth, seed: 1);
        TStorage[] grad = CreateStorage<TStorage>(batchSize * outputWidth, seed: 7);
        float[] expectedWeight = overwrite
            ? new float[outputWidth * inputWidth]
            : CreateFloats(outputWidth * inputWidth, seed: 3);
        float[] expectedBias = overwrite ? new float[outputWidth] : CreateFloats(outputWidth, seed: 5);
        float[] actualWeight = (float[])expectedWeight.Clone();
        float[] actualBias = (float[])expectedBias.Clone();
        if (overwrite)
        {
            Array.Fill(actualWeight, float.NaN);
            Array.Fill(actualBias, float.NaN);
        }

        ReferenceAscendingFma(
            input,
            grad,
            batchSize,
            outputWidth,
            inputWidth,
            expectedWeight,
            expectedBias,
            overwrite,
            useFma: batchSize >= SimdGemmTileSizes.BlockedBatchThreshold
        );
        SimdProjectionExecution.AccumulateDenseGradientRows<TStorage>(
            input,
            batchSize,
            inputWidth,
            grad,
            outputWidth,
            actualWeight,
            actualBias,
            maximumDegree: maximumDegree,
            overwrite: overwrite
        );
        return (ToBits(expectedWeight), ToBits(actualWeight), ToBits(expectedBias), ToBits(actualBias));
    }

    internal static void ReferenceAscendingFma<TStorage>(
        ReadOnlySpan<TStorage> input,
        ReadOnlySpan<TStorage> grad,
        int batchSize,
        int outputWidth,
        int inputWidth,
        Span<float> weight,
        Span<float> bias,
        bool overwrite,
        bool useFma = true
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        for (int outputRow = 0; outputRow < outputWidth; outputRow++)
        {
            if (!bias.IsEmpty)
            {
                float bSum = overwrite ? 0.0F : bias[outputRow];
                for (int batch = 0; batch < batchSize; batch++)
                {
                    bSum += float.CreateChecked(grad[(batch * outputWidth) + outputRow]);
                }

                bias[outputRow] = bSum;
            }

            for (int inputCol = 0; inputCol < inputWidth; inputCol++)
            {
                float wSum = overwrite ? 0.0F : weight[(outputRow * inputWidth) + inputCol];
                for (int batch = 0; batch < batchSize; batch++)
                {
                    float inputValue = float.CreateChecked(input[(batch * inputWidth) + inputCol]);
                    float gradValue = float.CreateChecked(grad[(batch * outputWidth) + outputRow]);
                    wSum = useFma
                        ? MathF.FusedMultiplyAdd(inputValue, gradValue, wSum)
                        : wSum + (inputValue * gradValue);
                }

                weight[(outputRow * inputWidth) + inputCol] = wSum;
            }
        }
    }

    internal static TStorage[] CreateStorage<TStorage>(int count, int seed)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float[] raw = CreateFloats(count, seed);
        TStorage[] result = new TStorage[count];
        for (int index = 0; index < count; index++)
        {
            result[index] =
                typeof(TStorage) == typeof(float)
                    ? TStorage.CreateChecked(raw[index])
                    : TStorage.CreateChecked(DataTypeOperations.ConvertScalarToBFloat16(raw[index]));
        }

        return result;
    }

    internal static TStorage[] CreateCancellationStorage<TStorage>(int batchSize, int outputWidth)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float[] pattern = [16384.0F, 0.25F, -16384.0F, 1.5F, -0.75F, 0.125F, 3.0F];
        TStorage[] result = new TStorage[batchSize * outputWidth];
        for (int batch = 0; batch < batchSize; batch++)
        {
            for (int outputRow = 0; outputRow < outputWidth; outputRow++)
            {
                float val = pattern[(batch + outputRow) % pattern.Length];
                result[(batch * outputWidth) + outputRow] =
                    typeof(TStorage) == typeof(float)
                        ? TStorage.CreateChecked(val)
                        : TStorage.CreateChecked(DataTypeOperations.ConvertScalarToBFloat16(val));
            }
        }

        return result;
    }

    internal static float[] CreateFloats(int count, int seed)
    {
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            values[index] = ((((index * 29) + (seed * 17)) % 97) - 48) * 0.03125F;
        }

        return values;
    }

    internal static uint[] ToBits(float[] values) => Array.ConvertAll(values, BitConverter.SingleToUInt32Bits);
}
