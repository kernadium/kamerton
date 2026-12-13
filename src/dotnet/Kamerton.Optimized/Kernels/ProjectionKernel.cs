using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>SIMD graph projection over canonical [output,input] parameter storage.</summary>
internal static class ProjectionKernel
{
    internal static FloatTensor<TStorage> Forward<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionExecutionWitness? witness = null,
        SimdGemmWorkspace? gemmWorkspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionKernelSupport.ValidateForwardInputs(input, weight, ProjectionRoleLabels.Projection);
        TStorage[] output = ProjectionKernelSupport.AllocateForwardOutput(
            input,
            weight,
            ProjectionRoleLabels.Projection.Result,
            out TensorShape outputShape
        );
        ExecuteForward(input, weight, new(output.AsMemory(), witness, Workspace: gemmWorkspace));
        return FloatTensor<TStorage>.TakeOwnership(output, outputShape, ProjectionRoleLabels.Projection.Result);
    }

    internal static void ForwardInto<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionForwardDestination<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionKernelSupport.ValidateForwardInputs(input, weight, ProjectionRoleLabels.Projection);
        ProjectionKernelSupport.RequireForwardDestination(input, weight, destination, ProjectionRoleLabels.Projection);
        ExecuteForward(input, weight, destination);
        KernelGuard.RequireFinite<TStorage>(destination.Values.Span, ProjectionRoleLabels.Projection.Result);
    }

    private static void ExecuteForward<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionForwardDestination<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ProjectionDimensions dimensions = ProjectionKernelSupport.RequireDimensions(input, weight);
        SimdProjectionExecution.ProjectRows(
            input.BorrowMemory(),
            dimensions.BatchSize,
            dimensions.InputWidth,
            weight.BorrowMemory(),
            dimensions.OutputWidth,
            destination.Values,
            prepared: destination.Rows,
            workspace: destination.Workspace
        );
        destination.Witness?.RecordCompletion();
    }

    internal static ProjectionBackwardResult<TStorage> Backward<TStorage>(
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
            ProjectionRoleLabels.Projection,
            out ProjectionDimensions dimensions,
            gemmWorkspace
        );
        float[] weightGradient = FloatTensor.AllocateUninitialized(weight.Shape, "Projection weight gradient");
        SimdProjectionExecution.AccumulateProjectionGradientRows(
            input.BorrowMemory(),
            dimensions.BatchSize,
            dimensions.InputWidth,
            resultGradient.BorrowMemory(),
            dimensions.OutputWidth,
            weightGradient.AsMemory(),
            overwrite: true,
            workspace: gemmWorkspace
        );
        return new ProjectionBackwardResult<TStorage>(
            FloatTensor<TStorage>.TakeOwnership(inputGradient, input.Shape, "Projection input gradient"),
            FloatTensor.TakeOwnership(weightGradient, weight.Shape, "Projection weight gradient")
        );
    }
}

/// <summary>Fresh gradients for projection input and canonical weight storage.</summary>
internal sealed record ProjectionBackwardResult<TStorage>(
    FloatTensor<TStorage> InputGradient,
    FloatTensor WeightGradient
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;

/// <summary>Caller-owned projection output plus its completion and reusable row owners.</summary>
internal readonly record struct ProjectionForwardDestination<TStorage>(
    Memory<TStorage> Values,
    ProjectionExecutionWitness? Witness,
    PreparedProjectionRows<TStorage>? Rows = null,
    SimdGemmWorkspace? Workspace = null
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
