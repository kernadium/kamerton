using System;
using System.Numerics;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.DataType;
using Kamerton.Educational.Kernels.NumericKernel;
using Kamerton.Educational.Kernels.Silu;

namespace Kamerton.Educational.Kernels.SwiGlu;

/// <summary>GRAPH-001 SwiGLU input gradients.</summary>
internal sealed record SwiGluBackwardResult(TensorView UpProjectionGradient, TensorView GateGradient);

/// <summary>Compound reverse evaluation over stored raw projections, with one store per branch gradient.</summary>
internal static class SwiGluBackward
{
    internal static SwiGluBackwardResult Execute(
        TensorView upProjection,
        TensorView gateProjection,
        TensorView resultGradient,
        ValidatedExecutionConfiguration executionConfiguration
    )
    {
        ArgumentNullException.ThrowIfNull(executionConfiguration);
        RequireShapes(upProjection, gateProjection, resultGradient);
        return executionConfiguration.Profile switch
        {
            EducationalExecutionProfile.Fp32Diagnostic => ExecuteTyped<float, Binary32KernelStorage>(
                upProjection,
                gateProjection,
                resultGradient
            ),
            EducationalExecutionProfile.Bfloat16Conformance => ExecuteTyped<BFloat16, BFloat16KernelStorage>(
                upProjection,
                gateProjection,
                resultGradient
            ),
            _ => throw new OperatorException(
                OperatorException.UnsupportedViewOrDtype,
                "Execution profile is outside the closed educational set."
            ),
        };
    }

    private static SwiGluBackwardResult ExecuteTyped<TStorage, TStorageSemantics>(
        TensorView upProjection,
        TensorView gateProjection,
        TensorView resultGradient
    )
        where TStorage : unmanaged
        where TStorageSemantics : struct, INumericKernelStorage<TStorage>
    {
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(upProjection, "SwiGLU-backward up projection");
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            gateProjection,
            "SwiGLU-backward gate projection"
        );
        NumericKernelTensor.RequireStorage<TStorage, TStorageSemantics>(
            resultGradient,
            "SwiGLU-backward result gradient"
        );
        SwiGluBackwardInputs<TStorage> inputs = new(upProjection, gateProjection, resultGradient);
        FreshMatrixWriter<TStorage, TStorageSemantics> upGradient = FreshMatrixWriter<
            TStorage,
            TStorageSemantics
        >.Allocate(upProjection.Shape[0], upProjection.Shape[1], "SwiGLU-backward up-projection gradient");
        FreshMatrixWriter<TStorage, TStorageSemantics> gateGradient = FreshMatrixWriter<
            TStorage,
            TStorageSemantics
        >.Allocate(upProjection.Shape[0], upProjection.Shape[1], "SwiGLU-backward gate gradient");
        for (ulong batch = 0; batch < upProjection.Shape[0]; batch++)
        {
            for (ulong feature = 0; feature < upProjection.Shape[1]; feature++)
            {
                SplitElement<TStorage, TStorageSemantics>(inputs, batch, feature, upGradient, gateGradient);
            }
        }

        return new SwiGluBackwardResult(upGradient.Admit(), gateGradient.Admit());
    }

    /// <summary>Splits one neuron's arriving gradient, storing up before gate exactly as the operator does.</summary>
    internal static void SplitElement<StorageElement, StorageSemantics>(
        SwiGluBackwardInputs<StorageElement> inputs,
        ulong batch,
        ulong feature,
        FreshMatrixWriter<StorageElement, StorageSemantics> upGradient,
        FreshMatrixWriter<StorageElement, StorageSemantics> gateGradient
    )
        where StorageElement : unmanaged
        where StorageSemantics : struct, INumericKernelStorage<StorageElement>
    {
        Span<ulong> indices = [batch, feature];
        float up = StorageSemantics.Load(
            inputs.Signals.UpStorage[inputs.Signals.UpProjection.GetStorageIndex(indices)],
            "SwiGLU-backward up projection"
        );
        float gate = StorageSemantics.Load(
            inputs.Signals.GateStorage[inputs.Signals.GateProjection.GetStorageIndex(indices)],
            "SwiGLU-backward gate projection"
        );
        float gradient = StorageSemantics.Load(
            inputs.GradientStorage[inputs.ResultGradient.GetStorageIndex(indices)],
            "SwiGLU-backward result gradient"
        );
        // GRAPH-001: dup = gradient * (gate * sigmoid(gate));
        // dgate = (gradient * up) * (sigmoid + gate*sigmoid*(1-sigmoid)).
        // Preserve the compound operation's wide intermediates and branch-store order.
        float sigmoid = SiluEvaluation.Sigmoid(gate);
        float silu = gate * sigmoid;
        float derivative = SiluEvaluation.Derivative(gate, sigmoid);
        upGradient.Store(batch, feature, gradient * silu);
        gateGradient.Store(batch, feature, gradient * up * derivative);
    }

    private static void RequireShapes(TensorView upProjection, TensorView gateProjection, TensorView resultGradient)
    {
        NumericKernelTensor.RequireRank(upProjection, 2, "SwiGLU-backward up projection");
        NumericKernelTensor.RequireRank(gateProjection, 2, "SwiGLU-backward gate projection");
        NumericKernelTensor.RequireRank(resultGradient, 2, "SwiGLU-backward result gradient");
        NumericKernelTensor.RequireSameDimensions(upProjection, gateProjection, "SwiGLU-backward projection");
        NumericKernelTensor.RequireSameDimensions(upProjection, resultGradient, "SwiGLU-backward result gradient");
    }
}
