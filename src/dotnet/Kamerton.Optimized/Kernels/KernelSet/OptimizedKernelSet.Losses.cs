using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <content>Dispatches the classification-loss operation pair.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache> SoftmaxCrossEntropyForward(
        TensorViewBinding logits,
        TensorViewBinding classIndex,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(logits);
        ArgumentNullException.ThrowIfNull(classIndex);
        FloatTensor<TStorage> boundLogits = logits.BindDirect<TStorage>("Softmax-cross-entropy logits");
        UInt32Tensor boundClassIndex = classIndex.BindDirectUnsigned32("Softmax-cross-entropy class index");
        SoftmaxCrossEntropyForwardResult result = SoftmaxCrossEntropyKernel.Forward(boundLogits, boundClassIndex);
        ulong sequence = AllocateCacheSequence();
        SoftmaxCrossEntropyForwardCache cache = new SoftmaxCrossEntropyForwardCacheState(
            cacheAuthority,
            sequence,
            scope,
            result.SoftmaxProbability,
            boundClassIndex
        );
        return new KernelForwardExecution<FloatTensor, SoftmaxCrossEntropyForwardCache>(
            result.Loss,
            cache,
            Receipt(
                "softmax_cross_entropy_forward",
                scope,
                [logits.Descriptor.ViewClass, classIndex.Descriptor.ViewClass],
                sequence
            )
        );
    }

    internal KernelExecution<FloatTensor<TStorage>> SoftmaxCrossEntropyBackward(
        SoftmaxCrossEntropyForwardCache cache,
        TensorViewBinding lossGradient,
        KernelExecutionScope scope
    )
    {
        SoftmaxCrossEntropyForwardCacheState state = RequireOwnedCache<SoftmaxCrossEntropyForwardCacheState>(
            cache,
            scope
        );
        ArgumentNullException.ThrowIfNull(lossGradient);
        FloatTensor boundGradient = lossGradient.BindDirectBinary32("Softmax-cross-entropy loss gradient");
        FloatTensor<TStorage> result = SoftmaxCrossEntropyKernel.Backward<TStorage>(
            state.SoftmaxProbability,
            state.ClassIndex,
            boundGradient
        );
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt("softmax_cross_entropy_backward", scope, [lossGradient.Descriptor.ViewClass], state.Sequence)
        );
    }
}
