using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Silu;

/// <summary>Branch-stable SiLU with one declared compute-mode result store.</summary>
internal static class SiluForward
{
    internal static TensorView Execute(
        TensorView gateProjection,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        ArgumentNullException.ThrowIfNull(gateProjection);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(gateProjection),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                gateProjection
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(TensorView input)
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(input, "SiLU input");
        ReadOnlySpan<TStorage> inputStorage = input.GetReadOnlyStorage<TStorage>();
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(input.Shape.ElementCount, "SiLU result");
        Span<ulong> completeIndices = stackalloc ulong[8];
        Span<ulong> indices = completeIndices[..input.Shape.Rank];
        indices.Clear();
        for (int resultIndex = 0; resultIndex < result.Length; resultIndex++)
        {
            float value = TStorageSemantics.Load(inputStorage[input.GetStorageIndex(indices)], "SiLU input");
            float sigmoid = SiluEvaluation.Sigmoid(value);
            result[resultIndex] = TStorageSemantics.Store(value * sigmoid, "SiLU result");
            NumericKernelTensor.AdvanceLogicalIndex(input.Shape, indices);
        }

        return TensorView.AdmitContiguous(result, input.Shape, TStorageSemantics.ElementDType);
    }
}
