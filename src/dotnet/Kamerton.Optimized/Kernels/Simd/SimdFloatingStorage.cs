using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Kamerton.Optimized.Kernels.Kernel;
using DataTypeOperations = Kamerton.DataTypes.DataTypeOperations;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Typed memory loads and declared stores around fp32 SIMD register arithmetic.</summary>
/// <remarks>
/// The loads and stores are inlined into the optimized kernels' loops; <see cref="Round"/> is the one that
/// cannot be.
/// </remarks>
internal static class SimdFloatingStorage<TStorage>
    where TStorage : unmanaged, IFloatingPointIeee754<TStorage>
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static float Load(TStorage value)
    {
        return float.CreateChecked(value);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static SimdFloatVector LoadVector(ReadOnlySpan<TStorage> source)
    {
        if (typeof(TStorage) == typeof(float))
        {
            return new SimdFloatVector(MemoryMarshal.Cast<TStorage, float>(source));
        }

        _ = FloatTensor<TStorage>.DataType;
        ReadOnlySpan<ushort> bits = MemoryMarshal.Cast<TStorage, ushort>(source);
        if (SimdFloatVector.UseWide)
        {
            Vector512<ushort> words = Vector512.Create(Vector256.Create(bits), Vector256<ushort>.Zero);
            return new SimdFloatVector((Vector512.WidenLower(words) << 16).AsSingle());
        }

        Vector<ushort> packed = bits.Length >= Vector<ushort>.Count ? new Vector<ushort>(bits) : PackPortableTail(bits);

        // Widen stored bf16 words directly into fp32 register lanes, not an fp32 tensor.
        return new SimdFloatVector(Vector.AsVectorSingle(Vector.WidenLower(packed) << 16));
    }

    // Kept out of line: its stack buffer would stop the hot vector load above from being inlined.
    private static Vector<ushort> PackPortableTail(ReadOnlySpan<ushort> bits)
    {
        Span<ushort> tail = stackalloc ushort[Vector<ushort>.Count];
        tail.Clear();
        bits[..Vector<float>.Count].CopyTo(tail);
        return new Vector<ushort>(tail);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void Store(float value, Span<TStorage> destination, int index)
    {
        destination[index] = Round(value);
    }

    // Its exception handler keeps this store out of line, so it is compiled optimized at its first call: tiered
    // compilation left this per-element store unoptimized for seconds in a fresh process.
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static TStorage Round(float value)
    {
        if (typeof(TStorage) == typeof(float))
        {
            return TStorage.CreateChecked(value);
        }

        _ = FloatTensor<TStorage>.DataType;
        try
        {
            return TStorage.CreateChecked(DataTypeOperations.ConvertScalarToBFloat16(value));
        }
        catch (NonFiniteException error)
        {
            throw new KernelException(
                KernelException.NonFinite,
                "The declared bf16 store must produce a finite value.",
                error
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static void StoreVector(SimdFloatVector value, Span<TStorage> destination)
    {
        if (typeof(TStorage) == typeof(float))
        {
            value.CopyTo(MemoryMarshal.Cast<TStorage, float>(destination));
            return;
        }

        _ = FloatTensor<TStorage>.DataType;
        SimdBFloat16Store.Store(value, MemoryMarshal.Cast<TStorage, ushort>(destination));
    }
}
