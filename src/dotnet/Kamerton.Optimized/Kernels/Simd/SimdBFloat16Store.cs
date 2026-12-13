using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using Kamerton.Optimized.Kernels.Kernel;

namespace Kamerton.Optimized.Kernels.Simd;

/// <summary>Finite-only round-to-nearest-even fp32-to-bf16 register stores.</summary>
/// <remarks>
/// Every BF16 register a forward writes goes through <see cref="Store"/>, <see cref="StoreWide"/> or
/// <see cref="StorePortable"/>, so they are compiled optimized at their first call: with tiered compilation they
/// stayed unoptimized for seconds in a fresh process.
/// </remarks>
internal static class SimdBFloat16Store
{
    // Contract constants: binary32/bfloat16 field layouts and the direct RNE store rule.
    // Changing one changes accepted/rounded words and requires renewed conversion KAT evidence.
    private const uint ExponentMask = 0x7F800000U;
    private const uint RoundingBias = 0x7FFFU;
    private const int DroppedBitCount = 16;
    private const uint LeastSignificantBitMask = 1U;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void Store(SimdFloatVector value, Span<ushort> destination)
    {
        if (SimdFloatVector.UseWide)
        {
            StoreWide(value.Wide, destination);
        }
        else
        {
            StorePortable(value.Portable, destination);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void StoreWide(Vector512<float> value, Span<ushort> destination)
    {
        Vector512<uint> bits = value.AsUInt32();
        Vector512<uint> exponent = Vector512.Create(ExponentMask);
        // An all-ones source exponent means NaN or infinity; refuse before any store.
        RequireFinite(!Vector512.EqualsAny(bits & exponent, exponent));
        // RNE word = (bits + (2^15 - 1) + kept_lsb) >> 16.
        // At an exact half, kept_lsb makes an odd retained word round up to even.
        Vector512<uint> lowestKeptBit = (bits >> DroppedBitCount) & Vector512.Create(LeastSignificantBitMask);
        Vector512<uint> rounded = bits + Vector512.Create(RoundingBias) + lowestKeptBit;
        // A finite input can round into infinity (including the signed overflow midpoint).
        RequireFinite(!Vector512.EqualsAny(rounded & exponent, exponent));
        Vector512<uint> keptWords = rounded >> DroppedBitCount;
        // Narrow packs our uint words followed by zero padding; only the lower half is output.
        Vector256<ushort> packedWords = Vector512.Narrow(keptWords, Vector512<uint>.Zero).GetLower();
        packedWords.CopyTo(destination);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void StorePortable(Vector<float> value, Span<ushort> destination)
    {
        Vector<uint> bits = Vector.AsVectorUInt32(value);
        Vector<uint> exponent = new(ExponentMask);
        // Refuse source NaN/infinity before computing or publishing any destination word.
        RequireFinite(!Vector.EqualsAny(bits & exponent, exponent));
        // Same RNE equation as the wide route: bias below half plus the retained parity bit.
        Vector<uint> lowestKeptBit = (bits >> DroppedBitCount) & new Vector<uint>(LeastSignificantBitMask);
        Vector<uint> rounded = bits + new Vector<uint>(RoundingBias) + lowestKeptBit;
        // Check rounding carry into infinity before any write, even for a late invalid lane.
        RequireFinite(!Vector.EqualsAny(rounded & exponent, exponent));
        Vector<uint> keptWords = rounded >> DroppedBitCount;
        // Narrow doubles the packed lane count: the upper half is zero padding, not output.
        Span<ushort> words = stackalloc ushort[Vector<ushort>.Count];
        Vector.Narrow(keptWords, Vector<uint>.Zero).CopyTo(words);
        words[..Vector<float>.Count].CopyTo(destination);
    }

    // Inlined: the stores call it twice per register.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void RequireFinite(bool finite)
    {
        if (!finite)
        {
            throw new KernelException(
                KernelException.NonFinite,
                "The declared bf16 store must produce a finite value."
            );
        }
    }
}
