using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;

namespace Kamerton.Educational.Kernels.Silu;

/// <summary>Branch-stable GRAPH-001 SiLU derivative evaluation.</summary>
internal static class SiluBackward
{
    internal static TensorView Execute(
        TensorView gateProjection,
        TensorView resultGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(gateProjection, resultGradient);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                gateProjection,
                resultGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                gateProjection,
                resultGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView gateProjection,
        TensorView resultGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            gateProjection,
            "SiLU-backward gate projection"
        );
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "SiLU-backward result gradient"
        );
        ReadOnlySpan<TStorage> gateStorage = gateProjection.GetReadOnlyStorage<TStorage>();
        ReadOnlySpan<TStorage> resultGradientStorage = resultGradient.GetReadOnlyStorage<TStorage>();
        TStorage[] inputGradient = NumericKernelTensor.Allocate<TStorage>(
            gateProjection.Shape.ElementCount,
            "SiLU-backward input gradient"
        );
        Span<ulong> completeIndices = stackalloc ulong[8];
        Span<ulong> indices = completeIndices[..gateProjection.Shape.Rank];
        indices.Clear();
        for (int destinationIndex = 0; destinationIndex < inputGradient.Length; destinationIndex++)
        {
            float gate = TStorageSemantics.Load(
                gateStorage[gateProjection.GetStorageIndex(indices)],
                "SiLU-backward gate projection"
            );
            float gradient = TStorageSemantics.Load(
                resultGradientStorage[resultGradient.GetStorageIndex(indices)],
                "SiLU-backward result gradient"
            );
            float sigmoid = SiluEvaluation.Sigmoid(gate);
            float derivative = SiluEvaluation.Derivative(gate, sigmoid);
            inputGradient[destinationIndex] = TStorageSemantics.Store(
                gradient * derivative,
                "SiLU-backward input gradient"
            );
            NumericKernelTensor.AdvanceLogicalIndex(gateProjection.Shape, indices);
        }

        return TensorView.AdmitContiguous(inputGradient, gateProjection.Shape, TStorageSemantics.ElementDType);
    }

    private static void RequireShapes(TensorView gateProjection, TensorView resultGradient)
    {
        ArgumentNullException.ThrowIfNull(gateProjection);
        ArgumentNullException.ThrowIfNull(resultGradient);
        if (!gateProjection.Shape.Equals(resultGradient.Shape))
        {
            throw new OperatorException(
                OperatorException.ShapeMismatch,
                "SiLU-backward tensor shapes must be identical."
            );
        }
    }
}
