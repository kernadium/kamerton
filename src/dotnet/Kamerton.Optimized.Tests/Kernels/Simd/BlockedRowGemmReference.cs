using System;
using System.Numerics;
using System.Runtime.InteropServices;
using Kamerton.Optimized.Kernels.Simd;
using static Kamerton.Optimized.Tests.Kernels.Simd.BlockedWeightGradientReference;

namespace Kamerton.Optimized.Tests.Kernels.Simd;

/// <summary>Exact scalar ascending-K reference and runner helpers for blocked dX and Forward GEMM tests.</summary>
internal static class BlockedRowGemmReference
{
    internal static (byte[] Expected, byte[] RowsActual, byte[] SpanActual) RunMatrixCase<TStorage>(
        int rows,
        int shared,
        int cols,
        int degree,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] left = CreateStorage<TStorage>(rows * shared, seed: 2);
        TStorage[] right = CreateStorage<TStorage>(shared * cols, seed: 6);
        byte[] expected = ReferenceMatrixMultiply<TStorage>(left, rows, shared, right, cols, useFma);
        TStorage[] rowsOut = CreateNaNStorage<TStorage>(rows * cols);
        TStorage[] spanOut = CreateNaNStorage<TStorage>(rows * cols);
        SimdMatrixExecution.MultiplyRows<TStorage>(left, rows, shared, right, cols, rowsOut, degree);
        SimdMatrixExecution.Multiply<TStorage>(left, rows, shared, right, cols, spanOut);
        return (expected, ToRawBytes<TStorage>(rowsOut), ToRawBytes<TStorage>(spanOut));
    }

    internal static (byte[] Expected, byte[] RowsOut, byte[] PrepOut, byte[] SpanOut) RunForwardCase<TStorage>(
        int batch,
        int inputWidth,
        int outputWidth,
        bool includeBias,
        int degree,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] input = CreateStorage<TStorage>(batch * inputWidth, seed: 1);
        TStorage[] weight = CreateStorage<TStorage>(outputWidth * inputWidth, seed: 5);
        TStorage[] bias = includeBias ? CreateStorage<TStorage>(outputWidth, seed: 9) : [];
        byte[] expected = ReferenceForward<TStorage>(input, batch, inputWidth, weight, outputWidth, bias, useFma);
        TStorage[] rowsOut = CreateNaNStorage<TStorage>(batch * outputWidth);
        TStorage[] prepOut = CreateNaNStorage<TStorage>(batch * outputWidth);
        TStorage[] spanOut = CreateNaNStorage<TStorage>(batch * outputWidth);
        SimdProjectionExecution.ProjectRowsWithBias<TStorage>(
            input,
            batch,
            inputWidth,
            weight,
            outputWidth,
            bias,
            rowsOut,
            degree
        );
        PreparedProjectionRows<TStorage> prepared = new(batch, degree, outputWidth);
        SimdProjectionExecution.ProjectRowsWithBias<TStorage>(
            input,
            batch,
            inputWidth,
            weight,
            outputWidth,
            bias,
            prepOut,
            degree,
            prepared
        );
        SimdProjectionExecution.ProjectWithBias<TStorage>(input, batch, inputWidth, weight, outputWidth, bias, spanOut);
        return (expected, ToRawBytes<TStorage>(rowsOut), ToRawBytes<TStorage>(prepOut), ToRawBytes<TStorage>(spanOut));
    }

    internal static (byte[] Expected, byte[] Actual) RunExplicitWidthCase<TStorage>(
        bool isForward,
        int rows,
        int shared,
        int cols,
        bool useWide
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] left = CreateStorage<TStorage>(rows * shared, seed: 3);
        TStorage[] right = CreateStorage<TStorage>(shared * cols, seed: 7);
        TStorage[] actual = CreateNaNStorage<TStorage>(rows * cols);
        if (isForward)
        {
            TStorage[] bias = CreateStorage<TStorage>(cols, seed: 11);
            byte[] expected = ReferenceForward<TStorage>(left, rows, shared, right, cols, bias, useFma: true);
            SimdGemmRowBlockedExecution.ExecuteForwardWithWidth<TStorage>(
                left,
                rows,
                shared,
                right,
                cols,
                bias,
                actual,
                maximumDegree: 1,
                useWide: useWide
            );
            return (expected, ToRawBytes<TStorage>(actual));
        }

        byte[] expectedDx = ReferenceMatrixMultiply<TStorage>(left, rows, shared, right, cols, useFma: true);
        SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<TStorage>(
            left,
            rows,
            shared,
            right,
            cols,
            actual,
            maximumDegree: 1,
            useWide: useWide
        );
        return (expectedDx, ToRawBytes<TStorage>(actual));
    }

    internal static void PopulateDiscriminatorOperands(
        float[] left,
        float[] right,
        int rows,
        int shared,
        int cols,
        bool isForward,
        float inputFactor,
        float weightFactor
    )
    {
        for (int row = 0; row < rows; row++)
        {
            left[row * shared] = -1.0F;
            left[(row * shared) + 1] = inputFactor;
        }

        if (isForward)
        {
            for (int col = 0; col < cols; col++)
            {
                right[col * shared] = 1.0F;
                right[(col * shared) + 1] = weightFactor;
            }
        }
        else
        {
            Array.Fill(right, 1.0F, 0, cols);
            Array.Fill(right, weightFactor, cols, cols);
        }
    }

    internal static void DispatchDiscriminator(
        float[] left,
        float[] right,
        float[] actual,
        int rows,
        int shared,
        int cols,
        bool isForward,
        int mode
    )
    {
        if (isForward)
        {
            if (mode == 0)
            {
                SimdProjectionExecution.ProjectRows<float>(left, rows, shared, right, cols, actual, maximumDegree: 1);
            }
            else if (mode == 3)
            {
                PreparedProjectionRows<float> prepared = new(rows, maximumDegree: 1, outputWidth: cols);
                SimdProjectionExecution.ProjectRows<float>(left, rows, shared, right, cols, actual, 1, prepared);
            }
            else
            {
                SimdGemmRowBlockedExecution.ExecuteForwardWithWidth<float>(
                    left,
                    rows,
                    shared,
                    right,
                    cols,
                    default,
                    actual,
                    maximumDegree: 1,
                    useWide: mode == 1
                );
            }

            return;
        }

        if (mode == 0)
        {
            SimdMatrixExecution.MultiplyRows<float>(left, rows, shared, right, cols, actual, maximumDegree: 1);
        }
        else if (mode == 3)
        {
            SimdMatrixExecution.Multiply<float>(left, rows, shared, right, cols, actual);
        }
        else
        {
            SimdGemmRowBlockedExecution.ExecuteMatrixMultiplyWithWidth<float>(
                left,
                rows,
                shared,
                right,
                cols,
                actual,
                maximumDegree: 1,
                useWide: mode == 1
            );
        }
    }

    internal static byte[] ReferenceMatrixMultiply<TStorage>(
        ReadOnlySpan<TStorage> left,
        int leftRows,
        int sharedDimension,
        ReadOnlySpan<TStorage> right,
        int rightColumns,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] result = new TStorage[checked(leftRows * rightColumns)];
        for (int row = 0; row < leftRows; row++)
        {
            for (int col = 0; col < rightColumns; col++)
            {
                float acc = 0.0F;
                for (int depth = 0; depth < sharedDimension; depth++)
                {
                    float leftVal = float.CreateChecked(left[(row * sharedDimension) + depth]);
                    float rightVal = float.CreateChecked(right[(depth * rightColumns) + col]);
                    acc = useFma ? MathF.FusedMultiplyAdd(rightVal, leftVal, acc) : acc + (leftVal * rightVal);
                }

                result[(row * rightColumns) + col] = SimdFloatingStorage<TStorage>.Round(acc);
            }
        }

        return ToRawBytes(result);
    }

    internal static byte[] ReferenceForward<TStorage>(
        ReadOnlySpan<TStorage> input,
        int batchSize,
        int inputWidth,
        ReadOnlySpan<TStorage> weight,
        int outputWidth,
        ReadOnlySpan<TStorage> bias,
        bool useFma
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] result = new TStorage[checked(batchSize * outputWidth)];
        bool includeBias = !bias.IsEmpty;
        for (int batch = 0; batch < batchSize; batch++)
        {
            ReadOnlySpan<TStorage> inputRow = input.Slice(batch * inputWidth, inputWidth);
            for (int feature = 0; feature < outputWidth; feature++)
            {
                ReadOnlySpan<TStorage> weightRow = weight.Slice(feature * inputWidth, inputWidth);
                float acc = useFma
                    ? DotAscendingFma(inputRow, weightRow)
                    : SimdMatrixExecution.Dot(inputRow, weightRow);
                if (includeBias)
                {
                    acc += float.CreateChecked(bias[feature]);
                }

                result[(batch * outputWidth) + feature] = SimdFloatingStorage<TStorage>.Round(acc);
            }
        }

        return ToRawBytes(result);
    }

    internal static TStorage[] CreateNaNStorage<TStorage>(int length)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] buffer = new TStorage[length];
        if (typeof(TStorage) == typeof(float))
        {
            MemoryMarshal.Cast<TStorage, float>(buffer.AsSpan()).Fill(float.NaN);
        }
        else
        {
            MemoryMarshal.Cast<TStorage, ushort>(buffer.AsSpan()).Fill(0x7FC0);
        }

        return buffer;
    }

    internal static byte[] ToRawBytes<TStorage>(ReadOnlySpan<TStorage> values)
        where TStorage : unmanaged => MemoryMarshal.AsBytes(values).ToArray();

    private static float DotAscendingFma<TStorage>(ReadOnlySpan<TStorage> left, ReadOnlySpan<TStorage> right)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        float acc = 0.0F;
        for (int depth = 0; depth < left.Length; depth++)
        {
            float leftVal = float.CreateChecked(left[depth]);
            float rightVal = float.CreateChecked(right[depth]);
            acc = MathF.FusedMultiplyAdd(rightVal, leftVal, acc);
        }

        return acc;
    }
}
