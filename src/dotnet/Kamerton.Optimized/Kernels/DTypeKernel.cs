using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using Kamerton.Contracts.Semantics;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Kernels.Simd;
using FloatTensor = Kamerton.Optimized.Kernels.FloatTensor<float>;

namespace Kamerton.Optimized.Kernels;

/// <summary>Typed activation conversion and generation-owned primary-parameter round-in.</summary>
internal static class DTypeKernel
{
    internal static FloatTensor<TStorage> Convert<TStorage>(
        FloatTensor<TStorage> source,
        ElementDType sourceDataType,
        ElementDType destinationDataType
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(source);
        if (FloatTensor<TStorage>.DataType != sourceDataType || destinationDataType != sourceDataType)
        {
            throw new KernelException(
                KernelException.UnsupportedViewOrDType,
                "The typed route requires matching source and destination activation storage."
            );
        }

        KernelGuard.RequireFinite(source, "Dtype-conversion source");
        return FloatTensor<TStorage>.Create(source.Values, source.Shape);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static FloatTensor<TStorage> FromPrimary<TStorage>(FloatTensor primary)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        ArgumentNullException.ThrowIfNull(primary);
        KernelGuard.RequireFinite(primary, "Primary parameter");
        if ((object)primary is FloatTensor<TStorage> sameStorage)
        {
            return sameStorage;
        }

        TStorage[] values = FloatTensor<TStorage>.Allocate(primary.Shape, "Compute parameter");
        ReadOnlySpan<float> source = primary.Values;
        Span<TStorage> destination = values;
        int laneCount = SimdExecution.LaneCount;
        int vectorEnd = destination.Length - (destination.Length % laneCount);
        int index = 0;
        for (; index < vectorEnd; index += laneCount)
        {
            SimdFloatingStorage<TStorage>.StoreVector(
                new SimdFloatVector(source.Slice(index, laneCount)),
                destination.Slice(index, laneCount)
            );
        }

        for (; index < destination.Length; index++)
        {
            SimdFloatingStorage<TStorage>.Store(source[index], values, index);
        }

        return FloatTensor<TStorage>.TakeOwnership(values, primary.Shape, "Compute parameter");
    }
}
