using System;
using System.Numerics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;

namespace Kamerton.Optimized.Kernels;

/// <summary>SIMD residual-addition forward and reverse operations.</summary>
internal static class ResidualKernel
{
    internal static FloatTensor<TStorage> Forward<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> blockDelta,
        int maximumDegree = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(residualStream, 2, "Residual stream");
        KernelGuard.RequireRank(blockDelta, 2, "Residual block delta");
        KernelGuard.RequireSameShape(residualStream, blockDelta, "Residual addition");
        KernelGuard.RequireFinite(residualStream, "Residual stream");
        KernelGuard.RequireFinite(blockDelta, "Residual block delta");
        TStorage[] output = FloatTensor<TStorage>.Allocate(residualStream.Shape, "Residual result");
        AddRows(residualStream, blockDelta, output.AsMemory(), maximumDegree);
        return FloatTensor<TStorage>.TakeOwnership(output, residualStream.Shape, "Residual result");
    }

    internal static void ForwardInto<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> blockDelta,
        Memory<TStorage> destination,
        int maximumDegree = 0,
        PreparedElementwiseRows<TStorage>? prepared = null
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(residualStream, 2, "Residual stream");
        KernelGuard.RequireRank(blockDelta, 2, "Residual block delta");
        KernelGuard.RequireSameShape(residualStream, blockDelta, "Residual addition");
        KernelGuard.RequireFinite(residualStream, "Residual stream");
        KernelGuard.RequireFinite(blockDelta, "Residual block delta");
        KernelGuard.RequireDestination(
            destination.Length,
            checked((int)residualStream.Shape.ElementCount),
            "Residual result"
        );
        if (prepared is not null && maximumDegree == 0)
        {
            prepared.RunResidual(residualStream.BorrowMemory(), blockDelta.BorrowMemory(), destination);
        }
        else
        {
            AddRows(residualStream, blockDelta, destination, maximumDegree);
        }
        KernelGuard.RequireFinite<TStorage>(destination.Span, "Residual result");
    }

    private static void AddRows<TStorage>(
        FloatTensor<TStorage> residualStream,
        FloatTensor<TStorage> blockDelta,
        Memory<TStorage> destination,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        int batchSize = checked((int)residualStream.Shape[0]);
        int width = checked((int)residualStream.Shape[1]);
        if (ParallelRowExecution.EffectiveElementwiseDegree(batchSize, width, maximumDegree) <= 1)
        {
            SimdExecution.Add(residualStream.Values, blockDelta.Values, destination.Span);
            return;
        }
        AddRowsParallel(
            residualStream.BorrowMemory(),
            blockDelta.BorrowMemory(),
            destination,
            batchSize,
            width,
            maximumDegree
        );
    }

    private static void AddRowsParallel<TStorage>(
        ReadOnlyMemory<TStorage> residualMemory,
        ReadOnlyMemory<TStorage> deltaMemory,
        Memory<TStorage> destination,
        int batchSize,
        int width,
        int maximumDegree
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ParallelRowExecution.ForEachElementwise(
            batchSize,
            width,
            batch =>
            {
                int offset = checked(batch * width);
                SimdExecution.Add(
                    residualMemory.Span.Slice(offset, width),
                    deltaMemory.Span.Slice(offset, width),
                    destination.Span.Slice(offset, width)
                );
            },
            maximumDegree
        );
    }

    internal static ResidualBackwardResult<TStorage> Backward<TStorage>(FloatTensor<TStorage> resultGradient)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        KernelGuard.RequireRank(resultGradient, 2, "Residual-backward result gradient");
        KernelGuard.RequireFinite(resultGradient, "Residual-backward result gradient");
        FloatTensor<TStorage> residualGradient = FloatTensor<TStorage>.Create(
            resultGradient.Values,
            resultGradient.Shape
        );
        FloatTensor<TStorage> downProjectionGradient = FloatTensor<TStorage>.Create(
            resultGradient.Values,
            resultGradient.Shape
        );
        return new ResidualBackwardResult<TStorage>(residualGradient, downProjectionGradient);
    }
}

/// <summary>Fresh gradients for both residual-addition operands.</summary>
internal sealed record ResidualBackwardResult<TStorage>(
    FloatTensor<TStorage> ResidualStreamGradient,
    FloatTensor<TStorage> DownProjectionGradient
)
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>;
