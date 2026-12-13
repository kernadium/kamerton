using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>Validated integer extents for a 2D projection over canonical [output,input] weights.</summary>
internal readonly record struct ProjectionDimensions(int BatchSize, int InputWidth, int OutputWidth);

/// <summary>Preallocated diagnostic role labels so zero-allocation forward paths never format strings.</summary>
internal sealed class ProjectionRoleLabels
{
    internal static ProjectionRoleLabels Dense { get; } = new("Dense");

    internal static ProjectionRoleLabels Projection { get; } = new("Projection");

    private ProjectionRoleLabels(string kernelName)
    {
        Input = $"{kernelName} input";
        Weight = $"{kernelName} weight";
        Bias = $"{kernelName} bias";
        Result = $"{kernelName} result";
        BackwardInput = $"{kernelName}-backward input";
        BackwardWeight = $"{kernelName}-backward weight";
        BackwardResultGradient = $"{kernelName}-backward result gradient";
        InputGradient = $"{kernelName} input gradient";
        DimensionMismatchWithBias =
            $"{kernelName} input, [output,input] weight, and output bias dimensions must match.";
        DimensionMismatchWithoutBias = $"{kernelName} input width must equal the [output,input] weight width.";
        BackwardDimensionMismatch = $"{kernelName}-backward input, weight, and result-gradient dimensions must match.";
    }

    internal string Input { get; }

    internal string Weight { get; }

    internal string Bias { get; }

    internal string Result { get; }

    internal string BackwardInput { get; }

    internal string BackwardWeight { get; }

    internal string BackwardResultGradient { get; }

    internal string InputGradient { get; }

    internal string DimensionMismatchWithBias { get; }

    internal string DimensionMismatchWithoutBias { get; }

    internal string BackwardDimensionMismatch { get; }
}

/// <summary>
/// Shared validation, output-allocation, and input-gradient helpers for dense and projection kernels.
/// </summary>
internal static class ProjectionKernelSupport
{
    internal static ProjectionDimensions RequireDimensions<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage> =>
        new(checked((int)input.Shape[0]), checked((int)input.Shape[1]), checked((int)weight.Shape[0]));

    internal static void RequireForwardShapes<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionRoleLabels labels,
        FloatTensor<TStorage>? bias = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(input, 2, labels.Input);
        KernelGuard.RequireRank(weight, 2, labels.Weight);
        if (bias is not null)
        {
            KernelGuard.RequireRank(bias, 1, labels.Bias);
            if (input.Shape[1] != weight.Shape[1] || bias.Shape[0] != weight.Shape[0])
            {
                throw new KernelException(KernelException.DimensionMismatch, labels.DimensionMismatchWithBias);
            }

            return;
        }

        if (input.Shape[1] != weight.Shape[1])
        {
            throw new KernelException(KernelException.DimensionMismatch, labels.DimensionMismatchWithoutBias);
        }
    }

    internal static void ValidateForwardInputs<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionRoleLabels labels,
        FloatTensor<TStorage>? bias = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireForwardShapes(input, weight, labels, bias);
        KernelGuard.RequireFinite(input, labels.Input);
        KernelGuard.RequireFinite(weight, labels.Weight);
        if (bias is not null)
        {
            KernelGuard.RequireFinite(bias, labels.Bias);
        }
    }

    internal static void RequireForwardDestination<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        ProjectionForwardDestination<TStorage> destination,
        ProjectionRoleLabels labels
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireDestination(
            destination.Values.Length,
            checked((int)(input.Shape[0] * weight.Shape[0])),
            labels.Result
        );
    }

    internal static TStorage[] AllocateForwardOutput<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        string resultRole,
        out TensorShape outputShape
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        _ = RequireDimensions(input, weight);
        outputShape = new TensorShape([input.Shape[0], weight.Shape[0]]);
        return FloatTensor<TStorage>.AllocateUninitialized(outputShape, resultRole);
    }

    internal static TStorage[] ValidateAndComputeInputGradient<TStorage>(
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight,
        FloatTensor<TStorage> resultGradient,
        ProjectionRoleLabels labels,
        out ProjectionDimensions dimensions,
        SimdGemmWorkspace? gemmWorkspace = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(input, 2, labels.BackwardInput);
        KernelGuard.RequireRank(weight, 2, labels.BackwardWeight);
        KernelGuard.RequireRank(resultGradient, 2, labels.BackwardResultGradient);
        if (
            input.Shape[0] != resultGradient.Shape[0]
            || input.Shape[1] != weight.Shape[1]
            || weight.Shape[0] != resultGradient.Shape[1]
        )
        {
            throw new KernelException(KernelException.DimensionMismatch, labels.BackwardDimensionMismatch);
        }

        KernelGuard.RequireFinite(input, labels.BackwardInput);
        KernelGuard.RequireFinite(weight, labels.BackwardWeight);
        KernelGuard.RequireFinite(resultGradient, labels.BackwardResultGradient);
        dimensions = RequireDimensions(input, weight);
        TStorage[] inputGradient = FloatTensor<TStorage>.AllocateUninitialized(input.Shape, labels.InputGradient);
        SimdMatrixExecution.MultiplyRows(
            resultGradient.BorrowMemory(),
            dimensions.BatchSize,
            dimensions.OutputWidth,
            weight.BorrowMemory(),
            dimensions.InputWidth,
            inputGradient.AsMemory(),
            workspace: gemmWorkspace
        );
        return inputGradient;
    }
}
