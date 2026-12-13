using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.Silu;

namespace Kamerton.Educational.Kernels.SwiGlu;

/// <summary>Compound raw-gate SwiGLU with one declared gated-activation store.</summary>
internal static class SwiGluForward
{
    internal static TensorView Execute(
        TensorView upProjection,
        TensorView gateProjection,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        NumericKernelTensor.RequireRank(upProjection, 2, "SwiGLU up projection");
        NumericKernelTensor.RequireRank(gateProjection, 2, "SwiGLU gate projection");
        NumericKernelTensor.RequireSameDimensions(upProjection, gateProjection, "SwiGLU projection");
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                upProjection,
                gateProjection
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                upProjection,
                gateProjection
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static TensorView ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView upProjection,
        TensorView gateProjection
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(upProjection, "SwiGLU up projection");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(gateProjection, "SwiGLU gate projection");
        SwiGluInputs<TStorage> inputs = new(upProjection, gateProjection);
        TStorage[] result = NumericKernelTensor.Allocate<TStorage>(upProjection.Shape.ElementCount, "SwiGLU result");
        int resultIndex = 0;
        for (ulong row = 0; row < upProjection.Shape[0]; row++)
        {
            for (ulong column = 0; column < upProjection.Shape[1]; column++)
            {
                result[resultIndex++] = TStorageSemantics.Store(
                    Element<TStorage, TStorageSemantics>(inputs, row, column),
                    "SwiGLU result"
                );
            }
        }

        return TensorView.AdmitContiguous(result, upProjection.Shape, TStorageSemantics.ElementDType);
    }

    /// <summary>Evaluates one compound activation without a separately rounded SiLU intermediate.</summary>
    internal static float Element<StorageElement, StorageSemantics>(
        SwiGluInputs<StorageElement> inputs,
        ulong row,
        ulong column
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        Span<ulong> indices = [row, column];
        float up = StorageSemantics.Load(
            inputs.UpStorage[inputs.UpProjection.GetStorageIndex(indices)],
            "SwiGLU up projection"
        );
        float gate = StorageSemantics.Load(
            inputs.GateStorage[inputs.GateProjection.GetStorageIndex(indices)],
            "SwiGLU gate projection"
        );
        // GRAPH-001 compound SwiGLU: activation = up * (gate * sigmoid(gate)).
        // SiLU stays wide; only the caller's gated-activation store rounds into the compute dtype.
        float silu = gate * SiluEvaluation.Sigmoid(gate);
        return up * silu;
    }
}
