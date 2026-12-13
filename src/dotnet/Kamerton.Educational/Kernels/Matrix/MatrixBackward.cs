using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Matrix;

/// <summary>GRAPH-001 bias-free projection input and weight gradients.</summary>
internal sealed record MatrixBackwardResult(TensorView InputGradient, TensorView WeightGradient);

/// <summary>
/// Matrix-projection backward evaluation with compute-mode input gradients and fp32 weight
/// gradients. This is the bias-free reverse primitive used by every trunk projection.
/// </summary>
internal static class MatrixBackward
{
    internal static MatrixBackwardResult Execute(
        TensorView input,
        TensorView weight,
        TensorView resultGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(input, weight, resultGradient);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                input,
                weight,
                resultGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                input,
                weight,
                resultGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static MatrixBackwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView input,
        TensorView weight,
        TensorView resultGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(input, "Matrix-backward input");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(weight, "Matrix-backward weight");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "Matrix-backward result gradient"
        );

        ReadOnlySpan<TStorage> inputStorage = input.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> weightStorage = weight.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> resultGradientStorage = resultGradient.GetReadOnlyStorage<TStorage>();
        TStorage[] inputGradient = NumericKernelTensor.Allocate<TStorage>(
            input.Shape.ElementCount,
            "Matrix-backward input gradient"
        );
        float[] weightGradient = NumericKernelTensor.Allocate<float>(
            weight.Shape.ElementCount,
            "Matrix-backward weight gradient"
        );

        ComputeInputGradient<TStorage, TStorageSemantics>(
            weight,
            resultGradient,
            weightStorage,
            resultGradientStorage,
            inputGradient
        );
        ComputeWeightGradient<TStorage, TStorageSemantics>(
            input,
            resultGradient,
            inputStorage,
            resultGradientStorage,
            weightGradient
        );

        return new MatrixBackwardResult(
            TensorView.AdmitContiguous(inputGradient, input.Shape, TStorageSemantics.ElementDType),
            TensorView.AdmitContiguous(weightGradient, weight.Shape, ElementDType.Binary32)
        );
    }

    private static void ComputeInputGradient<TStorage, TStorageSemantics>(
        TensorView weight,
        TensorView resultGradient,
        ReadOnlySpan<TStorage> weightStorage,
        ReadOnlySpan<TStorage> resultGradientStorage,
        Span<TStorage> inputGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        ulong batchSize = resultGradient.Shape[0];
        ulong outputWidth = resultGradient.Shape[1];
        ulong inputWidth = weight.Shape[1];
        Span<ulong> weightIndex = stackalloc ulong[2];
        Span<ulong> resultGradientIndex = stackalloc ulong[2];
        for (ulong batch = 0; batch < batchSize; batch++)
        {
            resultGradientIndex[0] = batch;
            for (ulong inputFeature = 0; inputFeature < inputWidth; inputFeature++)
            {
                weightIndex[1] = inputFeature;
                float sum = 0.0F;
                for (ulong outputFeature = 0; outputFeature < outputWidth; outputFeature++)
                {
                    weightIndex[0] = outputFeature;
                    resultGradientIndex[1] = outputFeature;
                    float gradient = TStorageSemantics.Load(
                        resultGradientStorage[resultGradient.GetStorageIndex(resultGradientIndex)],
                        "Matrix-backward result gradient"
                    );
                    float weightValue = TStorageSemantics.Load(
                        weightStorage[weight.GetStorageIndex(weightIndex)],
                        "Matrix-backward weight"
                    );
                    sum += gradient * weightValue;
                }

                inputGradient[NumericKernelTensor.Index2D(batch, inputFeature, inputWidth)] = TStorageSemantics.Store(
                    sum,
                    "Matrix-backward input gradient"
                );
            }
        }
    }

    private static void ComputeWeightGradient<TStorage, TStorageSemantics>(
        TensorView input,
        TensorView resultGradient,
        ReadOnlySpan<TStorage> inputStorage,
        ReadOnlySpan<TStorage> resultGradientStorage,
        Span<float> weightGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        ulong batchSize = input.Shape[0];
        ulong inputWidth = input.Shape[1];
        ulong outputWidth = resultGradient.Shape[1];
        Span<ulong> inputIndex = stackalloc ulong[2];
        Span<ulong> resultGradientIndex = stackalloc ulong[2];
        for (ulong outputFeature = 0; outputFeature < outputWidth; outputFeature++)
        {
            resultGradientIndex[1] = outputFeature;
            for (ulong inputFeature = 0; inputFeature < inputWidth; inputFeature++)
            {
                inputIndex[1] = inputFeature;
                float sum = 0.0F;
                for (ulong batch = 0; batch < batchSize; batch++)
                {
                    inputIndex[0] = batch;
                    resultGradientIndex[0] = batch;
                    float gradient = TStorageSemantics.Load(
                        resultGradientStorage[resultGradient.GetStorageIndex(resultGradientIndex)],
                        "Matrix-backward result gradient"
                    );
                    float inputValue = TStorageSemantics.Load(
                        inputStorage[input.GetStorageIndex(inputIndex)],
                        "Matrix-backward input"
                    );
                    sum += gradient * inputValue;
                }

                weightGradient[NumericKernelTensor.Index2D(outputFeature, inputFeature, inputWidth)] =
                    Binary32KernelStorage.Store(sum, "Matrix-backward weight gradient");
            }
        }
    }

    private static void RequireShapes(TensorView input, TensorView weight, TensorView resultGradient)
    {
        NumericKernelTensor.RequireRank(input, 2, "Matrix-backward input");
        NumericKernelTensor.RequireRank(weight, 2, "Matrix-backward weight");
        NumericKernelTensor.RequireRank(resultGradient, 2, "Matrix-backward result gradient");
        if (
            input.Shape[0] != resultGradient.Shape[0]
            || input.Shape[1] != weight.Shape[1]
            || weight.Shape[0] != resultGradient.Shape[1]
        )
        {
            throw new OperatorException(
                OperatorException.DimensionMismatch,
                "Matrix-backward input, weight, and result-gradient dimensions differ."
            );
        }
    }
}
