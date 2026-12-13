using System;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Project-owned portable-SIMD primitives for the resolved dotnet_optimized CPU route.</summary>
internal static class SimdExecution
{
    internal static bool IsAvailable => (SimdFloatVector.UseWide || Vector.IsHardwareAccelerated) && LaneCount > 1;

    internal static int LaneCount => SimdFloatVector.Count;

    // Inlined into the hot kernels that check it on every call.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void RequireAvailable()
    {
        if (!IsAvailable)
        {
            throw new KernelException(
                KernelException.SimdUnavailable,
                "The dotnet_optimized CPU route requires hardware-accelerated SIMD."
            );
        }
    }

    // Optimized at its first call: every residual addition of a forward runs this loop, and tiered compilation
    // kept it unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static int Add<TStorage>(
        ReadOnlySpan<TStorage> left,
        ReadOnlySpan<TStorage> right,
        Span<TStorage> destination
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireEqualLengths(left, right, destination);
        RequireAvailable();
        int vectorEnd = left.Length - (left.Length % LaneCount);
        if (typeof(TStorage) == typeof(float))
        {
            TensorPrimitives.Add(
                MemoryMarshal.Cast<TStorage, float>(left),
                MemoryMarshal.Cast<TStorage, float>(right),
                MemoryMarshal.Cast<TStorage, float>(destination)
            );
            return vectorEnd;
        }

        int index = 0;
        for (; index < vectorEnd; index += LaneCount)
        {
            SimdFloatVector sum =
                SimdFloatingStorage<TStorage>.LoadVector(left[index..])
                + SimdFloatingStorage<TStorage>.LoadVector(right[index..]);
            SimdFloatingStorage<TStorage>.StoreVector(sum, destination[index..]);
        }

        int executedVectorElementCount = index;
        for (; index < left.Length; index++)
        {
            float sum =
                SimdFloatingStorage<TStorage>.Load(left[index]) + SimdFloatingStorage<TStorage>.Load(right[index]);
            SimdFloatingStorage<TStorage>.Store(sum, destination, index);
        }

        return executedVectorElementCount;
    }

    internal static float MeanSquaredError<TStorage>(ReadOnlySpan<TStorage> prediction, ReadOnlySpan<TStorage> target)
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        if (prediction.Length != target.Length)
        {
            throw new ArgumentException("SIMD operands must have equal lengths.", nameof(target));
        }

        RequireAvailable();
        // Squared differences accumulate per runtime-width lane before ascending lane sum/tail.
        // The multiply and add stay separate; a wider width changes reduction grouping,
        // not the declared scalar formula or store boundaries.
        SimdFloatVector vectorSum = SimdFloatVector.Zero;
        int vectorEnd = prediction.Length - (prediction.Length % LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += LaneCount)
        {
            SimdFloatVector difference =
                SimdFloatingStorage<TStorage>.LoadVector(prediction[index..])
                - SimdFloatingStorage<TStorage>.LoadVector(target[index..]);
            vectorSum += difference * difference;
        }

        float squareSum = vectorSum.AddLanesInOrder(0.0F);

        for (; index < prediction.Length; index++)
        {
            float difference =
                SimdFloatingStorage<TStorage>.Load(prediction[index])
                - SimdFloatingStorage<TStorage>.Load(target[index]);
            squareSum += difference * difference;
        }

        return squareSum / prediction.Length;
    }

    internal static void MeanSquaredErrorGradient<TStorage>(
        ReadOnlySpan<TStorage> prediction,
        ReadOnlySpan<TStorage> target,
        float upstreamGradient,
        Span<TStorage> destination,
        int totalElementCount = 0
    )
        where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
    {
        RequireEqualLengths(prediction, target, destination);
        RequireAvailable();
        int divisor = totalElementCount > 0 ? totalElementCount : prediction.Length;
        if (typeof(TStorage) == typeof(float))
        {
            Span<float> floatDestination = MemoryMarshal.Cast<TStorage, float>(destination);
            TensorPrimitives.Subtract(
                MemoryMarshal.Cast<TStorage, float>(prediction),
                MemoryMarshal.Cast<TStorage, float>(target),
                floatDestination
            );
            TensorPrimitives.Multiply(floatDestination, 2.0F, floatDestination);
            TensorPrimitives.Divide(floatDestination, divisor, floatDestination);
            TensorPrimitives.Multiply(floatDestination, upstreamGradient, floatDestination);
            return;
        }

        SimdFloatVector two = new(2.0F);
        SimdFloatVector denominator = new(divisor);
        SimdFloatVector upstream = new(upstreamGradient);
        int vectorEnd = prediction.Length - (prediction.Length % LaneCount);
        int index = 0;
        for (; index < vectorEnd; index += LaneCount)
        {
            SimdFloatVector difference =
                SimdFloatingStorage<TStorage>.LoadVector(prediction[index..])
                - SimdFloatingStorage<TStorage>.LoadVector(target[index..]);
            SimdFloatVector gradient = two * difference / denominator * upstream;
            SimdFloatingStorage<TStorage>.StoreVector(gradient, destination[index..]);
        }

        for (; index < prediction.Length; index++)
        {
            float difference =
                SimdFloatingStorage<TStorage>.Load(prediction[index])
                - SimdFloatingStorage<TStorage>.Load(target[index]);
            float gradient = 2.0F * difference / divisor;
            SimdFloatingStorage<TStorage>.Store(gradient * upstreamGradient, destination, index);
        }
    }

    private static void RequireEqualLengths<TStorage>(
        ReadOnlySpan<TStorage> left,
        ReadOnlySpan<TStorage> right,
        ReadOnlySpan<TStorage> destination
    )
    {
        if (left.Length != right.Length || left.Length != destination.Length)
        {
            throw new ArgumentException("SIMD operands and destination must have equal lengths.");
        }
    }
}
