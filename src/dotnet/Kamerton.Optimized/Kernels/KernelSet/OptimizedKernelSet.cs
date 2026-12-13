using System;
using System.Numerics;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <summary>
/// Typed dotnet_optimized dispatch seam binding configuration, layouts, routes, and cache provenance around
/// monomorphic leaf arithmetic.
/// </summary>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly CacheAuthority cacheAuthority;
    private readonly System.Threading.Lock cacheSequenceLock = new();
    private readonly SimdGemmWorkspace? gemmWorkspace;
    private ulong nextCacheSequence;
    internal ProjectionExecutionWitness ProjectionWitness { get; } = new();

    internal OptimizedKernelSet(ConfigurationRecord configuration, SimdGemmWorkspace? gemmWorkspace = null)
    {
        ArgumentNullException.ThrowIfNull(configuration);
        this.gemmWorkspace = gemmWorkspace;
        if (
            !string.Equals(
                configuration.ExecutionConfiguration.MaterializationPermission,
                "forbid",
                StringComparison.Ordinal
            )
        )
        {
            throw new ArgumentException(
                "The current optimized route admits only explicit materialization refusal.",
                nameof(configuration)
            );
        }

        Route = KernelExecutionRoute.Capture(configuration.ExecutionConfiguration, FloatTensor<TStorage>.DataType);
        cacheAuthority = new CacheAuthority(Route);
    }

    internal KernelExecutionRoute Route { get; }

    internal static TensorViewBinding PreparePrimaryParameter(TensorViewBinding primary)
    {
        ArgumentNullException.ThrowIfNull(primary);
        FloatTensor parameter = primary.BindDirectBinary32("Primary parameter");
        return TensorViewBinding.Create(DTypeKernel.FromPrimary<TStorage>(parameter));
    }

    internal KernelExecution<FloatTensor<TStorage>> ConvertDType(
        TensorViewBinding source,
        ElementDType destinationDataType,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(source);
        FloatTensor<TStorage> boundSource = source.BindDirect<TStorage>("Dtype-conversion source");
        FloatTensor<TStorage> result = DTypeKernel.Convert(
            boundSource,
            source.Descriptor.ElementDType,
            destinationDataType
        );
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt("dtype_conversion", scope, [source.Descriptor.ViewClass], cacheSequence: null)
        );
    }

    internal KernelForwardExecution<FloatTensor<TStorage>, SiluForwardCache<TStorage>> SiluForward(
        TensorViewBinding gateProjection,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(gateProjection);
        FloatTensor<TStorage> boundGate = gateProjection.BindDirect<TStorage>("SiLU gate projection");
        FloatTensor<TStorage> result = SiluKernel.Forward(boundGate);
        ulong sequence = AllocateCacheSequence();
        SiluForwardCache<TStorage> cache = new SiluForwardCacheState(cacheAuthority, sequence, scope, boundGate);
        return new KernelForwardExecution<FloatTensor<TStorage>, SiluForwardCache<TStorage>>(
            result,
            cache,
            Receipt("silu_forward", scope, [gateProjection.Descriptor.ViewClass], sequence)
        );
    }

    internal KernelExecution<FloatTensor<TStorage>> SiluBackward(
        SiluForwardCache<TStorage> cache,
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        SiluForwardCacheState state = RequireOwnedCache<SiluForwardCacheState>(cache, scope);
        ArgumentNullException.ThrowIfNull(resultGradient);
        FloatTensor<TStorage> boundGradient = resultGradient.BindDirect<TStorage>("SiLU result gradient");
        FloatTensor<TStorage> result = SiluKernel.Backward(state.GateProjection, boundGradient);
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt("silu_backward", scope, [resultGradient.Descriptor.ViewClass], state.Sequence)
        );
    }

    internal KernelForwardExecution<FloatTensor<TStorage>, SwiGluForwardCache<TStorage>> SwiGluForward(
        TensorViewBinding upProjection,
        TensorViewBinding gateProjection,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(upProjection);
        ArgumentNullException.ThrowIfNull(gateProjection);
        FloatTensor<TStorage> boundUp = upProjection.BindDirect<TStorage>("SwiGLU up projection");
        FloatTensor<TStorage> boundGate = gateProjection.BindDirect<TStorage>("SwiGLU gate projection");
        FloatTensor<TStorage> result = SwiGluKernel.Forward(boundUp, boundGate);
        ulong sequence = AllocateCacheSequence();
        SwiGluForwardCache<TStorage> cache = new SwiGluForwardCacheState(
            cacheAuthority,
            sequence,
            scope,
            boundUp,
            boundGate
        );
        return new KernelForwardExecution<FloatTensor<TStorage>, SwiGluForwardCache<TStorage>>(
            result,
            cache,
            Receipt(
                "swiglu_forward",
                scope,
                [upProjection.Descriptor.ViewClass, gateProjection.Descriptor.ViewClass],
                sequence
            )
        );
    }

    internal KernelExecution<SwiGluBackwardResult<TStorage>> SwiGluBackward(
        SwiGluForwardCache<TStorage> cache,
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        SwiGluForwardCacheState state = RequireOwnedCache<SwiGluForwardCacheState>(cache, scope);
        ArgumentNullException.ThrowIfNull(resultGradient);
        FloatTensor<TStorage> boundGradient = resultGradient.BindDirect<TStorage>("SwiGLU result gradient");
        SwiGluBackwardResult<TStorage> result = SwiGluKernel.Backward(
            state.UpProjection,
            state.GateProjection,
            boundGradient
        );
        return new KernelExecution<SwiGluBackwardResult<TStorage>>(
            result,
            Receipt("swiglu_backward", scope, [resultGradient.Descriptor.ViewClass], state.Sequence)
        );
    }

    internal KernelExecution<FloatTensor<TStorage>> ResidualForward(
        TensorViewBinding residualStream,
        TensorViewBinding blockDelta,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(residualStream);
        ArgumentNullException.ThrowIfNull(blockDelta);
        FloatTensor<TStorage> boundResidual = residualStream.BindDirect<TStorage>("Residual stream");
        FloatTensor<TStorage> boundDelta = blockDelta.BindDirect<TStorage>("Residual block delta");
        FloatTensor<TStorage> result = ResidualKernel.Forward(boundResidual, boundDelta);
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt(
                "residual_forward",
                scope,
                [residualStream.Descriptor.ViewClass, blockDelta.Descriptor.ViewClass],
                cacheSequence: null
            )
        );
    }

    internal KernelExecution<ResidualBackwardResult<TStorage>> ResidualBackward(
        TensorViewBinding resultGradient,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(resultGradient);
        FloatTensor<TStorage> boundGradient = resultGradient.BindDirect<TStorage>("Residual result gradient");
        ResidualBackwardResult<TStorage> result = ResidualKernel.Backward(boundGradient);
        return new KernelExecution<ResidualBackwardResult<TStorage>>(
            result,
            Receipt("residual_backward", scope, [resultGradient.Descriptor.ViewClass], cacheSequence: null)
        );
    }

    internal KernelForwardExecution<FloatTensor, MeanSquaredErrorForwardCache<TStorage>> MeanSquaredErrorForward(
        TensorViewBinding prediction,
        TensorViewBinding target,
        KernelExecutionScope scope
    )
    {
        ArgumentNullException.ThrowIfNull(prediction);
        ArgumentNullException.ThrowIfNull(target);
        FloatTensor<TStorage> boundPrediction = prediction.BindDirect<TStorage>("MSE prediction");
        FloatTensor<TStorage> boundTarget = target.BindDirect<TStorage>("MSE target");
        FloatTensor result = MeanSquaredErrorKernel.Forward(boundPrediction, boundTarget);
        ulong sequence = AllocateCacheSequence();
        MeanSquaredErrorForwardCache<TStorage> cache = new MeanSquaredErrorForwardCacheState(
            cacheAuthority,
            sequence,
            scope,
            boundPrediction,
            boundTarget
        );
        return new KernelForwardExecution<FloatTensor, MeanSquaredErrorForwardCache<TStorage>>(
            result,
            cache,
            Receipt(
                "mean_squared_error_forward",
                scope,
                [prediction.Descriptor.ViewClass, target.Descriptor.ViewClass],
                sequence
            )
        );
    }

    internal KernelExecution<FloatTensor<TStorage>> MeanSquaredErrorBackward(
        MeanSquaredErrorForwardCache<TStorage> cache,
        TensorViewBinding lossGradient,
        KernelExecutionScope scope
    )
    {
        MeanSquaredErrorForwardCacheState state = RequireOwnedCache<MeanSquaredErrorForwardCacheState>(cache, scope);
        ArgumentNullException.ThrowIfNull(lossGradient);
        FloatTensor boundGradient = lossGradient.BindDirectBinary32("MSE loss gradient");
        FloatTensor<TStorage> result = MeanSquaredErrorKernel.Backward(state.Prediction, state.Target, boundGradient);
        return new KernelExecution<FloatTensor<TStorage>>(
            result,
            Receipt("mean_squared_error_backward", scope, [lossGradient.Descriptor.ViewClass], state.Sequence)
        );
    }

    private KernelExecutionReceipt Receipt(
        string operationId,
        KernelExecutionScope scope,
        ReadOnlySpan<TensorViewClass> viewClasses,
        ulong? cacheSequence
    )
    {
        ArgumentNullException.ThrowIfNull(scope);
        return new KernelExecutionReceipt(operationId, scope, Route, viewClasses, cacheSequence);
    }

    private ulong AllocateCacheSequence()
    {
        lock (cacheSequenceLock)
        {
            try
            {
                return checked(++nextCacheSequence);
            }
            catch (OverflowException error)
            {
                throw new KernelException(
                    KernelException.StaleOrMissingCache,
                    "Kernel forward-cache sequence is exhausted.",
                    error
                );
            }
        }
    }
}
