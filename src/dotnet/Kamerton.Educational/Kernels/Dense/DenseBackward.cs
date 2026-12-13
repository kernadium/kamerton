using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.Matrix;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Dense;

/// <summary>GRAPH-001 dense-projection input, weight, and bias gradients.</summary>
internal sealed record DenseBackwardResult(
    TensorView InputGradient,
    TensorView WeightGradient,
    TensorView BiasGradient
);

/// <summary>
/// Affine-projection backward evaluation. The bias-free matrix derivative is owned by
/// <see cref="MatrixBackward"/>; this operator adds only the affine bias reduction.
/// </summary>
internal static class DenseBackward
{
    internal static DenseBackwardResult Execute(
        TensorView input,
        TensorView weight,
        TensorView resultGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        MatrixBackwardResult matrix = MatrixBackward.Execute(input, weight, resultGradient, executionConfiguration);
        TensorView biasGradient = executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ComputeBiasGradient<float, Binary32KernelStorage>(
                resultGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ComputeBiasGradient<BFloat16, BFloat16KernelStorage>(
                resultGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
        return new DenseBackwardResult(matrix.InputGradient, matrix.WeightGradient, biasGradient);
    }

    private static TensorView ComputeBiasGradient<TStorage, TStorageSemantics>(TensorView resultGradient)
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "Dense-backward result gradient"
        );
        ReadOnlySpan<TStorage> resultGradientStorage = resultGradient.GetReadOnlyStorage<TStorage>();
        ulong batchSize = resultGradient.Shape[0];
        ulong outputWidth = resultGradient.Shape[1];
        float[] biasGradient = NumericKernelTensor.Allocate<float>(outputWidth, "Dense-backward bias gradient");
        Span<ulong> resultGradientIndex = stackalloc ulong[2];
        for (ulong outputFeature = 0; outputFeature < outputWidth; outputFeature++)
        {
            resultGradientIndex[1] = outputFeature;
            float sum = 0.0F;
            for (ulong batch = 0; batch < batchSize; batch++)
            {
                resultGradientIndex[0] = batch;
                sum += TStorageSemantics.Load(
                    resultGradientStorage[resultGradient.GetStorageIndex(resultGradientIndex)],
                    "Dense-backward result gradient"
                );
            }

            biasGradient[checked((int)outputFeature)] = Binary32KernelStorage.Store(
                sum,
                "Dense-backward bias gradient"
            );
        }

        return TensorView.AdmitContiguous(biasGradient, new TensorShape([outputWidth]), ElementDType.Binary32);
    }
}
