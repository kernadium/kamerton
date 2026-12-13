using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <content>Dispatches the matrix, dense, and RMSNorm operation cluster.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal KernelExecution<FloatTensor<TStorage>> MatrixMultiplication(
        TensorViewBinding left,
        TensorViewBinding right,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(left);
        ArgumentNullException.ThrowIfNull(right);
        FloatTensor<TStorage> boundLeft = left.BindDirect<TStorage>("Matrix-multiplication left operand");
        FloatTensor<TStorage> boundRight = right.BindDirect<TStorage>("Matrix-multiplication right operand");
        FloatTensor<TStorage> result = MatrixKernel.Multiply(boundLeft, boundRight, gemmWorkspace);
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt(
                "matrix_multiplication",
                scope,
                [left.Descriptor.ViewClass, right.Descriptor.ViewClass],
                cacheSequence: null
            )
        );
    }

    internal KernelForwardExecution<FloatTensor<TStorage>, DenseForwardCache<TStorage>> DenseForward(
        TensorViewBinding input,
        TensorViewBinding weight,
        TensorViewBinding bias,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(bias);
        FloatTensor<TStorage> boundInput = input.BindDirect<TStorage>("Dense input");
        FloatTensor<TStorage> boundWeight = weight.BindDirect<TStorage>("Dense weight");
        FloatTensor<TStorage> boundBias = bias.BindDirect<TStorage>("Dense bias");
        FloatTensor<TStorage> result = DenseKernel.Forward(
            boundInput,
            boundWeight,
            boundBias,
            ProjectionWitness,
            gemmWorkspace
        );
        ulong sequence = AllocateCacheSequence();
        DenseForwardCache<TStorage> cache = new DenseForwardCacheState(
            cacheAuthority,
            sequence,
            scope,
            boundInput,
            boundWeight
        );
        return new KernelForwardExecution<FloatTensor<TStorage>, DenseForwardCache<TStorage>>(
            result,
            cache,
            Receipt(
                "dense_forward",
                scope,
                [input.Descriptor.ViewClass, weight.Descriptor.ViewClass, bias.Descriptor.ViewClass],
                sequence
            )
        );
    }

    internal KernelExecution<DenseBackwardResult<TStorage>> DenseBackward(
        DenseForwardCache<TStorage> cache,
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        DenseForwardCacheState state = RequireOwnedCache<DenseForwardCacheState>(cache, scope);
        ArgumentNullException.ThrowIfNull(resultGradient);
        FloatTensor<TStorage> boundGradient = resultGradient.BindDirect<TStorage>("Dense result gradient");
        DenseBackwardResult<TStorage> result = DenseKernel.Backward(
            state.Input,
            state.Weight,
            boundGradient,
            gemmWorkspace
        );
        return new KernelExecution<DenseBackwardResult<TStorage>>(
            result,
            Receipt("dense_backward", scope, [resultGradient.Descriptor.ViewClass], state.Sequence)
        );
    }

    internal KernelForwardExecution<FloatTensor<TStorage>, RmsNormForwardCache<TStorage>> RmsNormForward(
        TensorViewBinding residualStream,
        TensorViewBinding normalizationScale,
        double epsilon,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(residualStream);
        ArgumentNullException.ThrowIfNull(normalizationScale);
        FloatTensor<TStorage> boundResidual = residualStream.BindDirect<TStorage>("RMSNorm residual stream");
        FloatTensor<TStorage> boundScale = normalizationScale.BindDirect<TStorage>("RMSNorm scale");
        RmsNormForwardResult<TStorage> result = RmsNormKernel.Forward(boundResidual, boundScale, epsilon);
        ulong sequence = AllocateCacheSequence();
        RmsNormForwardCache<TStorage> cache = new RmsNormForwardCacheState(
            cacheAuthority,
            sequence,
            scope,
            boundResidual,
            boundScale,
            result.MeanSquare,
            result.InverseRootMeanSquare
        );
        return new KernelForwardExecution<FloatTensor<TStorage>, RmsNormForwardCache<TStorage>>(
            result.Normalized,
            cache,
            Receipt(
                "rms_norm_forward",
                scope,
                [residualStream.Descriptor.ViewClass, normalizationScale.Descriptor.ViewClass],
                sequence
            )
        );
    }

    internal KernelExecution<RmsNormBackwardResult<TStorage>> RmsNormBackward(
        RmsNormForwardCache<TStorage> cache,
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        RmsNormForwardCacheState state = RequireOwnedCache<RmsNormForwardCacheState>(cache, scope);
        ArgumentNullException.ThrowIfNull(resultGradient);
        FloatTensor<TStorage> boundGradient = resultGradient.BindDirect<TStorage>("RMSNorm result gradient");
        RmsNormBackwardResult<TStorage> result = RmsNormKernel.Backward(
            state.ResidualStream,
            state.NormalizationScale,
            state.InverseRootMeanSquare,
            boundGradient
        );
        return new KernelExecution<RmsNormBackwardResult<TStorage>>(
            result,
            Receipt("rms_norm_backward", scope, [resultGradient.Descriptor.ViewClass], state.Sequence)
        );
    }
}
