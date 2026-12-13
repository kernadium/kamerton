using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Dense;

/// <summary>GRAPH-001 affine output-head result.</summary>
internal sealed record DenseForwardResult(TensorView Result, int MaterializationRecordCount);

/// <summary>
/// Bias-bearing output projection with one result store after the wide dot product and bias addition.
/// </summary>
internal static class DenseForward
{
    internal static DenseForwardResult Execute(
        TensorView input,
        TensorView weight,
        TensorView bias,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(input, weight, bias);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                input,
                weight,
                bias
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                input,
                weight,
                bias
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static DenseForwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView input,
        TensorView weight,
        TensorView bias
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(input, "Dense input");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(weight, "Dense weight");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(bias, "Dense bias");

        TensorView transposedWeight = weight.TransposeRankTwo();
        TensorShape outputShape = MatrixMultiplication.CreateOutputShape(input.Shape[0], weight.Shape[0]);
        MatrixProductInputs<TStorage> inputs = new(input, transposedWeight);
        ReadOnlySpan<TStorage> biasStorage = bias.GetReadOnlyStorage<TStorage>();
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(outputShape.ElementCount, "Dense result");
        ulong rows = outputShape[0];
        ulong columns = outputShape[1];
        Span<ulong> biasIndex = stackalloc ulong[1];
        for (ulong row = 0; row < rows; row++)
        {
            for (ulong column = 0; column < columns; column++)
            {
                biasIndex[0] = column;
                int resultIndex = NumericKernelTensor.Index2D(row, column, columns);
                float matrixValue = MatrixMultiplication.Element<TStorage, TStorageSemantics>(inputs, row, column);
                float biasValue = TStorageSemantics.Load(biasStorage[bias.GetStorageIndex(biasIndex)], "Dense bias");
                result[resultIndex] = TStorageSemantics.Store(matrixValue + biasValue, "Dense result");
            }
        }

        return new DenseForwardResult(
            TensorView.AdmitContiguous(result, outputShape, TStorageSemantics.ElementDType),
            0
        );
    }

    private static void RequireShapes(TensorView input, TensorView weight, TensorView bias)
    {
        NumericKernelTensor.RequireRank(input, 2, "Dense input");
        NumericKernelTensor.RequireRank(weight, 2, "Dense weight");
        NumericKernelTensor.RequireRank(bias, 1, "Dense bias");
        if (input.Shape[1] != weight.Shape[1] || bias.Shape[0] != weight.Shape[0])
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "Dense input, [output,input] weight, and output bias shapes differ."
            );
        }
    }
}
