using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <content>Dispatches graph projections over canonical [output,input] weights.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal KernelExecution<FloatTensor<TStorage>> ProjectionForward(
        TensorViewBinding input,
        TensorViewBinding weight,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(weight);
        TensorViewBinding logicalWeight = weight.TransposeRankTwo();
        FloatTensor<TStorage> boundInput = input.BindDirect<TStorage>("Projection input");
        FloatTensor<TStorage> boundWeight = weight.BindDirect<TStorage>("Projection weight");
        FloatTensor<TStorage> result = ProjectionKernel.Forward(
            boundInput,
            boundWeight,
            ProjectionWitness,
            gemmWorkspace
        );
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt(
                "matrix_multiplication",
                scope,
                [input.Descriptor.ViewClass, logicalWeight.Descriptor.ViewClass],
                cacheSequence: null
            )
        );
    }

    internal KernelExecution<ProjectionBackwardResult<TStorage>> ProjectionBackward(
        TensorViewBinding input,
        TensorViewBinding weight,
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(resultGradient);
        TensorViewBinding logicalResultGradient = resultGradient.TransposeRankTwo();
        ProjectionBackwardResult<TStorage> result = ProjectionKernel.Backward(
            input.BindDirect<TStorage>("Projection-backward input"),
            weight.BindDirect<TStorage>("Projection-backward weight"),
            resultGradient.BindDirect<TStorage>("Projection-backward result gradient"),
            gemmWorkspace
        );
        return new KernelExecution<ProjectionBackwardResult<TStorage>>(
            result,
            [
                Receipt(
                    "matrix_multiplication",
                    scope,
                    [resultGradient.Descriptor.ViewClass, weight.Descriptor.ViewClass],
                    cacheSequence: null
                ),
                Receipt(
                    "matrix_multiplication",
                    scope,
                    [logicalResultGradient.Descriptor.ViewClass, input.Descriptor.ViewClass],
                    cacheSequence: null
                ),
            ]
        );
    }
}
