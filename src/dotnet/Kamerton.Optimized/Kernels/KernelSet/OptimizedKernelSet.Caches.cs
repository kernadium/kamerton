using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <summary>Opaque handle to state retained by a SiLU forward invocation.</summary>
internal abstract class SiluForwardCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private protected SiluForwardCache() { }

    internal abstract FloatTensor<TStorage> GateProjection { get; }

    internal abstract ulong Sequence { get; }
}

/// <summary>Opaque handle to state retained by a SwiGLU forward invocation.</summary>
internal abstract class SwiGluForwardCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private protected SwiGluForwardCache() { }

    internal abstract FloatTensor<TStorage> GateProjection { get; }

    internal abstract ulong Sequence { get; }

    internal abstract FloatTensor<TStorage> UpProjection { get; }
}

/// <summary>Opaque handle to state retained by an MSE forward invocation.</summary>
internal abstract class MeanSquaredErrorForwardCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private protected MeanSquaredErrorForwardCache() { }

    internal abstract FloatTensor<TStorage> Prediction { get; }

    internal abstract ulong Sequence { get; }

    internal abstract FloatTensor<TStorage> Target { get; }
}

/// <summary>Opaque handle to state retained by a dense forward invocation.</summary>
internal abstract class DenseForwardCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private protected DenseForwardCache() { }

    internal abstract FloatTensor<TStorage> Input { get; }

    internal abstract ulong Sequence { get; }

    internal abstract FloatTensor<TStorage> Weight { get; }
}

/// <summary>Opaque handle to state retained by an RMSNorm forward invocation.</summary>
internal abstract class RmsNormForwardCache<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private protected RmsNormForwardCache() { }

    internal abstract FloatTensor InverseRootMeanSquare { get; }

    internal abstract FloatTensor MeanSquare { get; }

    internal abstract FloatTensor<TStorage> NormalizationScale { get; }

    internal abstract FloatTensor<TStorage> ResidualStream { get; }

    internal abstract ulong Sequence { get; }
}

/// <summary>Opaque handle to state retained by a softmax-loss forward invocation.</summary>
internal abstract class SoftmaxCrossEntropyForwardCache
{
    private protected SoftmaxCrossEntropyForwardCache() { }

    internal abstract UInt32Tensor ClassIndex { get; }

    internal abstract ulong Sequence { get; }

    internal abstract FloatTensor SoftmaxProbability { get; }
}

/// <content>Owns unforgeable leaf-cache authorities and immutable retained operands.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private sealed class CacheAuthority(KernelExecutionRoute route)
    {
        internal KernelExecutionRoute Route { get; } = route;
    }

    private sealed class CacheBinding(CacheAuthority authority, ulong sequence, KernelExecutionScope scope)
    {
        private readonly CacheAuthority authority = authority;

        internal ulong Sequence { get; } = sequence;

        internal KernelExecutionScope Scope { get; } = scope;

        internal bool Matches(
            object expectedAuthority,
            KernelExecutionRoute expectedRoute,
            KernelExecutionScope expectedScope
        )
        {
            return ReferenceEquals(authority, expectedAuthority)
                && authority.Route == expectedRoute
                && Scope == expectedScope;
        }
    }

    private interface ICacheState
    {
        CacheBinding Binding { get; }
    }

    private sealed class SiluForwardCacheState : SiluForwardCache<TStorage>, ICacheState
    {
        private readonly CacheBinding binding;

        internal SiluForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor<TStorage> gateProjection
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            GateProjection = gateProjection;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override FloatTensor<TStorage> GateProjection { get; }

        internal override ulong Sequence => binding.Sequence;
    }

    private sealed class SwiGluForwardCacheState : SwiGluForwardCache<TStorage>, ICacheState
    {
        private readonly CacheBinding binding;

        internal SwiGluForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor<TStorage> upProjection,
            FloatTensor<TStorage> gateProjection
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            UpProjection = upProjection;
            GateProjection = gateProjection;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override FloatTensor<TStorage> GateProjection { get; }

        internal override ulong Sequence => binding.Sequence;

        internal override FloatTensor<TStorage> UpProjection { get; }
    }

    private sealed class MeanSquaredErrorForwardCacheState : MeanSquaredErrorForwardCache<TStorage>, ICacheState
    {
        private readonly CacheBinding binding;

        internal MeanSquaredErrorForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor<TStorage> prediction,
            FloatTensor<TStorage> target
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            Prediction = prediction;
            Target = target;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override FloatTensor<TStorage> Prediction { get; }

        internal override ulong Sequence => binding.Sequence;

        internal override FloatTensor<TStorage> Target { get; }
    }

    private sealed class DenseForwardCacheState : DenseForwardCache<TStorage>, ICacheState
    {
        private readonly CacheBinding binding;

        internal DenseForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor<TStorage> input,
            FloatTensor<TStorage> weight
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            Input = input;
            Weight = weight;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override FloatTensor<TStorage> Input { get; }

        internal override ulong Sequence => binding.Sequence;

        internal override FloatTensor<TStorage> Weight { get; }
    }

    private sealed class RmsNormForwardCacheState : RmsNormForwardCache<TStorage>, ICacheState
    {
        private readonly CacheBinding binding;

        internal RmsNormForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor<TStorage> residualStream,
            FloatTensor<TStorage> normalizationScale,
            FloatTensor meanSquare,
            FloatTensor inverseRootMeanSquare
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            ResidualStream = residualStream;
            NormalizationScale = normalizationScale;
            MeanSquare = meanSquare;
            InverseRootMeanSquare = inverseRootMeanSquare;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override FloatTensor InverseRootMeanSquare { get; }

        internal override FloatTensor MeanSquare { get; }

        internal override FloatTensor<TStorage> NormalizationScale { get; }

        internal override FloatTensor<TStorage> ResidualStream { get; }

        internal override ulong Sequence => binding.Sequence;
    }

    private sealed class SoftmaxCrossEntropyForwardCacheState : SoftmaxCrossEntropyForwardCache, ICacheState
    {
        private readonly CacheBinding binding;

        internal SoftmaxCrossEntropyForwardCacheState(
            CacheAuthority authority,
            ulong sequence,
            KernelExecutionScope scope,
            FloatTensor softmaxProbability,
            UInt32Tensor classIndex
        )
        {
            binding = new CacheBinding(authority, sequence, scope);
            SoftmaxProbability = softmaxProbability;
            ClassIndex = classIndex;
        }

        CacheBinding ICacheState.Binding => binding;

        internal override UInt32Tensor ClassIndex { get; }

        internal override ulong Sequence => binding.Sequence;

        internal override FloatTensor SoftmaxProbability { get; }
    }

    private TState RequireOwnedCache<TState>(object? cache, KernelExecutionScope scope)
        where TState : class, ICacheState
    {
        ArgumentNullException.ThrowIfNull(scope);
        return cache is TState state && state.Binding.Matches(cacheAuthority, Route, scope)
            ? state
            : throw new KernelException(
                KernelException.StaleOrMissingCache,
                "Backward cache does not belong to this engine, batch, and parameter generation."
            );
    }
}
