using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <content>Rebinds already validated native persisted operands without evaluating forward kernels.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal RmsNormForwardCache<TStorage> RestoreNormalization(
        KernelExecutionScope scope,
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> normalizationScale,
        FloatTensor meanSquare,
        FloatTensor inverseRootMeanSquare
    )
    {
        return new RmsNormForwardCacheState(
            cacheAuthority,
            AllocateCacheSequence(),
            scope,
            residualStream,
            normalizationScale,
            meanSquare,
            inverseRootMeanSquare
        );
    }

    internal SwiGluForwardCache<TStorage> RestoreSwiGlu(
        KernelExecutionScope scope,
        FloatTensor<TStorage> upProjection,
        FloatTensor<TStorage> gateProjection
    )
    {
        return new SwiGluForwardCacheState(
            cacheAuthority,
            AllocateCacheSequence(),
            scope,
            upProjection,
            gateProjection
        );
    }

    internal DenseForwardCache<TStorage> RestoreDense(
        KernelExecutionScope scope,
        FloatTensor<TStorage> input,
        FloatTensor<TStorage> weight
    )
    {
        return new DenseForwardCacheState(cacheAuthority, AllocateCacheSequence(), scope, input, weight);
    }
}
