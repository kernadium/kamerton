using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;

namespace Kamerton.DataTypes;

/// <summary>Vectorized IEEE 754 finiteness checks shared by binary32 and bfloat16 validation boundaries.</summary>
internal static class FiniteSpanValidation
{
    private const uint Binary32ExponentMask = 0x7F80_0000U;
    private const ushort BFloat16ExponentMask = 0x7F80;

    /// <summary>Returns whether any binary32 element is NaN or infinity.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool ContainsNonFinite(ReadOnlySpan<float> values)
    {
        return HasAllExponentBitsSet(MemoryMarshal.Cast<float, uint>(values), Binary32ExponentMask);
    }

    /// <summary>Returns whether any bfloat16 element is NaN or infinity.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static bool ContainsNonFinite(ReadOnlySpan<BFloat16> values)
    {
        return HasAllExponentBitsSet(MemoryMarshal.Cast<BFloat16, ushort>(values), BFloat16ExponentMask);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool HasAllExponentBitsSet<TBits>(ReadOnlySpan<TBits> bits, TBits exponentMask)
        where TBits : unmanaged, IBinaryInteger<TBits>
    {
        int index = 0;
        if (Vector512.IsHardwareAccelerated && bits.Length >= Vector512<TBits>.Count)
        {
            if (HasNonFiniteWide(bits, exponentMask, out index))
            {
                return true;
            }
        }
        else if (Vector.IsHardwareAccelerated && bits.Length >= Vector<TBits>.Count)
        {
            if (HasNonFinitePortable(bits, exponentMask, out index))
            {
                return true;
            }
        }

        for (; index < bits.Length; index++)
        {
            if ((bits[index] & exponentMask) == exponentMask)
            {
                return true;
            }
        }

        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool HasNonFiniteWide<TBits>(ReadOnlySpan<TBits> bits, TBits exponentMask, out int processed)
        where TBits : unmanaged, IBinaryInteger<TBits>
    {
        int width = Vector512<TBits>.Count;
        int limit = bits.Length - width;
        Vector512<TBits> mask = Vector512.Create(exponentMask);
        int index = 0;
        for (; index <= limit; index += width)
        {
            Vector512<TBits> laneBits = Vector512.Create(bits.Slice(index, width));
            if (Vector512.EqualsAny(laneBits & mask, mask))
            {
                processed = index;
                return true;
            }
        }

        processed = index;
        return false;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool HasNonFinitePortable<TBits>(ReadOnlySpan<TBits> bits, TBits exponentMask, out int processed)
        where TBits : unmanaged, IBinaryInteger<TBits>
    {
        int width = Vector<TBits>.Count;
        int limit = bits.Length - width;
        Vector<TBits> mask = new(exponentMask);
        int index = 0;
        for (; index <= limit; index += width)
        {
            Vector<TBits> laneBits = new(bits.Slice(index, width));
            if (Vector.EqualsAny(laneBits & mask, mask))
            {
                processed = index;
                return true;
            }
        }

        processed = index;
        return false;
    }
}
