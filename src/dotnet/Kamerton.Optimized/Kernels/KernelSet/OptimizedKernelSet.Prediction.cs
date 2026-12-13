using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels.KernelSet;

/// <content>Unretained destination execution with unchanged layout and sequence admission.</content>
internal sealed partial class OptimizedKernelSet<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    internal void ProjectionForwardInto(
        TensorViewBinding input,
        TensorViewBinding weight,
        Memory<TStorage> destination,
        PreparedProjectionRows<TStorage> rows
    )
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(weight);
        weight.RequireTransposeRankTwo();
        ProjectionKernel.ForwardInto(
            input.BindDirect<TStorage>("Projection input"),
            weight.BindDirect<TStorage>("Projection weight"),
            new(destination, ProjectionWitness, rows)
        );
    }

    internal void DenseForwardInto(
        TensorViewBinding input,
        TensorViewBinding weight,
        TensorViewBinding bias,
        Memory<TStorage> destination,
        PreparedProjectionRows<TStorage> rows
    )
    {
        ArgumentNullException.ThrowIfNull(input);
        ArgumentNullException.ThrowIfNull(weight);
        ArgumentNullException.ThrowIfNull(bias);
        DenseKernel.ForwardInto(
            input.BindDirect<TStorage>("Dense input"),
            weight.BindDirect<TStorage>("Dense weight"),
            bias.BindDirect<TStorage>("Dense bias"),
            new(destination, ProjectionWitness, rows)
        );
        _ = AllocateCacheSequence();
    }

    internal void RmsNormForwardInto(
        TensorViewBinding residual,
        TensorViewBinding scale,
        double epsilon,
        RmsNormForwardDestination<TStorage> destination,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
    {
        ArgumentNullException.ThrowIfNull(residual);
        ArgumentNullException.ThrowIfNull(scale);
        RmsNormKernel.ForwardInto(
            residual.BindDirect<TStorage>("RMSNorm residual stream"),
            scale.BindDirect<TStorage>("RMSNorm scale"),
            epsilon,
            destination,
            prepared: prepared
        );
        _ = AllocateCacheSequence();
    }

    internal void SwiGluForwardInto(
        TensorViewBinding up,
        TensorViewBinding gate,
        Memory<TStorage> destination,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
    {
        ArgumentNullException.ThrowIfNull(up);
        ArgumentNullException.ThrowIfNull(gate);
        SwiGluKernel.ForwardInto(
            up.BindDirect<TStorage>("SwiGLU up projection"),
            gate.BindDirect<TStorage>("SwiGLU gate projection"),
            destination,
            prepared: prepared
        );
        _ = AllocateCacheSequence();
    }

    internal static void ResidualForwardInto(
        TensorViewBinding residual,
        TensorViewBinding delta,
        Memory<TStorage> destination,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
    {
        ArgumentNullException.ThrowIfNull(residual);
        ArgumentNullException.ThrowIfNull(delta);
        ResidualKernel.ForwardInto(
            residual.BindDirect<TStorage>("Residual stream"),
            delta.BindDirect<TStorage>("Residual block delta"),
            destination,
            prepared: prepared
        );
    }
}
