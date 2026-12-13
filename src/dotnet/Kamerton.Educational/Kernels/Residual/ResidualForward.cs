using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Residual;

/// <summary>GRAPH-001 residual addition with one declared compute-mode store.</summary>
internal static class ResidualForward
{
    internal static TensorView Execute(
        TensorView residualStream,
        TensorView blockDelta,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        NumericKernelTensor.RequireRank(residualStream, 2, "Residual stream");
        NumericKernelTensor.RequireRank(blockDelta, 2, "Residual block delta");
        NumericKernelTensor.RequireSameDimensions(residualStream, blockDelta, "Residual addition");
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                residualStream,
                blockDelta
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                residualStream,
                blockDelta
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView residualStream,
        TensorView blockDelta
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(residualStream, "Residual stream");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(blockDelta, "Residual block delta");
        ReadOnlySpan<TStorage> residualStorage = residualStream.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> deltaStorage = blockDelta.GetReadOnlyStorage<TStorage>();
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(
            residualStream.Shape.ElementCount,
            "Residual result"
        );
        Span<ulong> indices = stackalloc ulong[2];
        int resultIndex = 0;
        for (ulong row = 0; row < residualStream.Shape[0]; row++)
        {
            indices[0] = row;
            for (ulong column = 0; column < residualStream.Shape[1]; column++)
            {
                indices[1] = column;
                float residual = TStorageSemantics.Load(
                    residualStorage[residualStream.GetStorageIndex(indices)],
                    "Residual stream"
                );
                float delta = TStorageSemantics.Load(
                    deltaStorage[blockDelta.GetStorageIndex(indices)],
                    "Residual block delta"
                );
                result[resultIndex++] = TStorageSemantics.Store(residual + delta, "Residual result");
            }
        }

        return TensorView.AdmitContiguous(result, residualStream.Shape, TStorageSemantics.ElementDType);
    }
}
