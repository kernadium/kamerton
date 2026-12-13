using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>SIMD affine output projection and reverse evaluation.</summary>
internal static class DenseKernel
{
    internal static FloatTensor<TStorage> Forward<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        FloatTensor<TStorage> bias,
        ProjectionExecutionWitness? witness = null,
        SimdGemmWorkspace? gemmWorkspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionKernelSupport.ValidateForwardInputs(input, weight, ProjectionRoleLabels.Dense, bias);
        TStorage[] output = ProjectionKernelSupport.AllocateForwardOutput(
            input,
            weight,
            ProjectionRoleLabels.Dense.Result,
            out TensorShape outputShape
        );
        ExecuteForward(input, weight, bias, new(output.AsMemory(), witness, Workspace: gemmWorkspace));
        return FloatTensor<TStorage>.TakeOwnership(output, outputShape, ProjectionRoleLabels.Dense.Result);
    }

    internal static void ForwardInto<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        FloatTensor<TStorage> bias,
        ProjectionForwardDestination<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionKernelSupport.ValidateForwardInputs(input, weight, ProjectionRoleLabels.Dense, bias);
        ProjectionKernelSupport.RequireForwardDestination(input, weight, destination, ProjectionRoleLabels.Dense);
        ExecuteForward(input, weight, bias, destination);
        KernelGuard.RequireFinite<TStorage>(destination.Values.Span, ProjectionRoleLabels.Dense.Result);
    }

    private static void ExecuteForward<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        FloatTensor<TStorage> bias,
        ProjectionForwardDestination<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionDimensions dimensions = ProjectionKernelSupport.RequireDimensions(input, weight);
        SimdProjectionExecution.ProjectRowsWithBias(
            input.BorrowMemory(),
            dimensions.BatchSize,
            dimensions.InputWidth,
            weight.BorrowMemory(),
            dimensions.OutputWidth,
            bias.BorrowMemory(),
            destination.Values,
            prepared: destination.Rows,
            workspace: destination.Workspace
        );
        destination.Witness?.RecordCompletion();
    }

    internal static DenseBackwardResult<TStorage> Backward<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        FloatTensor<TStorage> resultGradient,
        SimdGemmWorkspace? gemmWorkspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        TStorage[] inputGradient = ProjectionKernelSupport.ValidateAndComputeInputGradient(
            input,
            weight,
            resultGradient,
            ProjectionRoleLabels.Dense,
            out ProjectionDimensions dimensions,
            gemmWorkspace
        );
        float[] weightGradient = FloatTensor.AllocateUninitialized(weight.Shape, "Dense weight gradient");
        TensorShape biasShape = new([weight.Shape[0]]);
        float[] biasGradient = FloatTensor.AllocateUninitialized(biasShape, "Dense bias gradient");
        SimdProjectionExecution.AccumulateDenseGradientRows(
            input.BorrowMemory(),
            dimensions.BatchSize,
            dimensions.InputWidth,
            resultGradient.BorrowMemory(),
            dimensions.OutputWidth,
            weightGradient.AsMemory(),
            biasGradient.AsMemory(),
            overwrite: true,
            workspace: gemmWorkspace
        );
        return new DenseBackwardResult<TStorage>(
            FloatTensor<TStorage>.TakeOwnership(inputGradient, input.Shape, "Dense input gradient"),
            FloatTensor.TakeOwnership(weightGradient, weight.Shape, "Dense weight gradient"),
            FloatTensor.TakeOwnership(biasGradient, biasShape, "Dense bias gradient")
        );
    }
}

/// <summary>Typed activation gradient and fp32 parameter gradients for an affine projection.</summary>
internal sealed record DenseBackwardResult<TStorage>(
    FloatTensor<TStorage> InputGradient,
    FloatTensor WeightGradient,
    FloatTensor BiasGradient
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
