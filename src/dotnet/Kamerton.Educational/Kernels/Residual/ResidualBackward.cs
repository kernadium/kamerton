using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Residual;

/// <summary>GRAPH-001 gradients for both residual-addition inputs.</summary>
internal sealed record ResidualBackwardResult(TensorView ResidualStreamGradient, TensorView DownProjectionGradient);

/// <summary>Produces two fresh compute-mode copies of the next residual-stream gradient.</summary>
internal static class ResidualBackward
{
    internal static ResidualBackwardResult Execute(
        TensorView resultGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        NumericKernelTensor.RequireRank(resultGradient, 2, "Residual-backward result gradient");
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(resultGradient),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                resultGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static ResidualBackwardResult ExecuteTyped<TStorage, TStorageSemantics>(TensorView resultGradient)
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "Residual-backward result gradient"
        );
        ReadOnlySpan<TStorage> resultGradientStorage = resultGradient.GetReadOnlyStorage<TStorage>();
        TStorage[] residualGradient = NumericKernelTensor.Allocate<TStorage>(
            resultGradient.Shape.ElementCount,
            "Residual-backward residual-stream gradient"
        );
        TStorage[] downProjectionGradient = NumericKernelTensor.Allocate<TStorage>(
            resultGradient.Shape.ElementCount,
            "Residual-backward down-projection gradient"
        );
        Span<ulong> indices = stackalloc ulong[2];
        int destinationIndex = 0;
        for (ulong batch = 0; batch < resultGradient.Shape[0]; batch++)
        {
            indices[0] = batch;
            for (ulong feature = 0; feature < resultGradient.Shape[1]; feature++)
            {
                indices[1] = feature;
                float gradient = TStorageSemantics.Load(
                    resultGradientStorage[resultGradient.GetStorageIndex(indices)],
                    "Residual-backward result gradient"
                );
                residualGradient[destinationIndex] = TStorageSemantics.Store(
                    gradient,
                    "Residual-backward residual-stream gradient"
                );
                downProjectionGradient[destinationIndex] = TStorageSemantics.Store(
                    gradient,
                    "Residual-backward down-projection gradient"
                );
                destinationIndex++;
            }
        }

        return new ResidualBackwardResult(
            TensorView.AdmitContiguous(residualGradient, resultGradient.Shape, TStorageSemantics.ElementDType),
            TensorView.AdmitContiguous(downProjectionGradient, resultGradient.Shape, TStorageSemantics.ElementDType)
        );
    }
}
