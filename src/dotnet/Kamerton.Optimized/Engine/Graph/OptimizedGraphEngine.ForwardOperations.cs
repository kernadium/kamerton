using System.Collections.Generic;
using System.Numerics;
using Kamerton.Optimized.Kernels;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.KernelSet;

namespace Kamerton.Optimized.Engine.Graph;

/// <content>The existing graph ordering chooses retained evidence or private destinations per operation.</content>
internal sealed partial class OptimizedGraphEngine<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    private readonly record struct ForwardOperationContext(
        KernelExecutionScope? Scope,
        ICollection<KernelExecutionReceipt>? Receipts
    );

    private static TensorViewBinding BindForward(
        FloatTensor<TStorage> tensor,
        OptimizedPredictionWorkspace<TStorage>? workspace
    ) => workspace is null ? Bind(tensor) : workspace.Binding(tensor);

    private FloatTensor<TStorage> ProjectForward(
        TensorViewBinding input,
        TensorViewBinding weight,
        ForwardOperationContext context,
        PredictionTensorStorage<TStorage>? destination
    )
    {
        if (destination is not null)
        {
            kernels.ProjectionForwardInto(input, weight, destination.Values, destination.Rows!);
            return destination.Tensor;
        }
        KernelExecution<FloatTensor<TStorage>> result = kernels.ProjectionForward(input, weight, context.Scope!);
        Trace(context.Receipts, result);
        return result.Value;
    }

    private (FloatTensor<TStorage>, RmsNormForwardCache<TStorage>?) NormalizeForward(
        TensorViewBinding residual,
        TensorViewBinding scale,
        ForwardOperationContext context,
        (PredictionTensorStorage<TStorage> Values, PredictionRmsStatistics Statistics)? destination
    )
    {
        if (destination is { } storage)
        {
            kernels.RmsNormForwardInto(
                residual,
                scale,
                configuration.ModelConfiguration.RmsEpsilon,
                storage.Statistics.Destination(storage.Values.Values),
                storage.Values.ElementwiseRows
            );
            return (storage.Values.Tensor, null);
        }
        KernelForwardExecution<FloatTensor<TStorage>, RmsNormForwardCache<TStorage>> result = kernels.RmsNormForward(
            residual,
            scale,
            configuration.ModelConfiguration.RmsEpsilon,
            context.Scope!
        );
        Trace(context.Receipts, result);
        return (result.Value, result.Cache);
    }

    private (FloatTensor<TStorage>, SwiGluForwardCache<TStorage>?) GateForward(
        TensorViewBinding up,
        TensorViewBinding gate,
        ForwardOperationContext context,
        PredictionTensorStorage<TStorage>? destination
    )
    {
        if (destination is not null)
        {
            kernels.SwiGluForwardInto(up, gate, destination.Values, destination.ElementwiseRows);
            return (destination.Tensor, null);
        }
        KernelForwardExecution<FloatTensor<TStorage>, SwiGluForwardCache<TStorage>> result = kernels.SwiGluForward(
            up,
            gate,
            context.Scope!
        );
        Trace(context.Receipts, result);
        return (result.Value, result.Cache);
    }

    private FloatTensor<TStorage> AddResidualForward(
        TensorViewBinding residual,
        TensorViewBinding delta,
        ForwardOperationContext context,
        PredictionTensorStorage<TStorage>? destination
    )
    {
        if (destination is not null)
        {
            OptimizedKernelSet<TStorage>.ResidualForwardInto(
                residual,
                delta,
                destination.Values,
                destination.ElementwiseRows
            );
            return destination.Tensor;
        }
        KernelExecution<FloatTensor<TStorage>> result = kernels.ResidualForward(residual, delta, context.Scope!);
        Trace(context.Receipts, result);
        return result.Value;
    }
}
