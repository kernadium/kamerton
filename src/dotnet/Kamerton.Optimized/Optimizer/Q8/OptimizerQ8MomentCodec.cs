using System;
using System.Numerics;
using System.Numerics.Tensors;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using Kamerton.Contracts.V1.OptimizerArtifacts;
using Kamerton.OptimizerSupport;

namespace Kamerton.Optimized.Optimizer.Q8;

/// <summary>Encodes and decodes the persisted OPT-STATE-001 q8 moment representation.</summary>
internal readonly struct OptimizerQ8MomentCodec : IOptimizerQ8BlockEncoder
{
    /// <summary>Encodes one finite logical fp32 moment into tensor-local 256-element blocks.</summary>
    internal static BlockwiseQ8MomentStorage Encode(
        ParameterShapeDescriptor descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment
    )
    {
        OptimizerQ8MomentTraversal.RequireLogicalMomentShape(descriptor, momentKind, logicalMoment);
        return OptimizerQ8MomentTraversal.EncodeValidatedMoment<OptimizerQ8MomentCodec>(
            descriptor,
            momentKind,
            logicalMoment
        );
    }

    /// <summary>Encodes exactly one nonempty tensor-local block from bounded logical scratch.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float EncodeBlock(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        Span<byte> destinationCodes
    )
    {
        OptimizerQ8MomentTraversal.RequireBlockShape(momentKind, logicalMoment, destinationCodes);
        return EncodeValidatedBlock(momentKind, logicalMoment, Q8MomentLookupTable.For(momentKind), destinationCodes);
    }

    /// <summary>Encodes one pre-validated nonempty tensor-local block with a hoisted lookup table.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static float EncodeValidatedBlock(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        Q8MomentLookupTable lookup,
        Span<byte> destinationCodes
    )
    {
        uint scaleBits = Q8MomentBlockValidation.ValidateAndGetMaximumMagnitudeBits(logicalMoment, momentKind);
        if (scaleBits == 0U)
        {
            destinationCodes.Fill(
                momentKind == OptimizerMomentKind.First
                    ? OptimizerQ8Codebooks.SignedZeroCode
                    : OptimizerQ8Codebooks.UnsignedZeroCode
            );
            return 0.0F;
        }

        float scale = BitConverter.UInt32BitsToSingle(scaleBits);
        EncodeNonzeroBlock(logicalMoment, scale, lookup, destinationCodes);
        return scale;
    }

    /// <summary>Decodes one tensor-local q8 block as exact binary32 RNE scale * codebook[code].</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void DecodeBlock(BlockwiseQ8MomentStorage storage, int blockNumber, Span<float> destination)
    {
        ReadOnlySpan<byte> codes = OptimizerQ8MomentTraversal.RequireDecodeBlock(
            storage,
            blockNumber,
            destination.Length,
            out float scale,
            out ReadOnlySpan<float> codebook
        );
        DecodeValidatedBlock(codes, scale, codebook, destination);
    }

    /// <summary>Decodes one pre-validated tensor-local q8 block using a hoisted authenticated codebook.</summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static void DecodeValidatedBlock(
        ReadOnlySpan<byte> codes,
        float scale,
        ReadOnlySpan<float> codebook,
        Span<float> destination
    )
    {
        if (!float.IsFinite(scale))
        {
            throw new OptimizerException("Exact q8 arithmetic requires finite binary32 operands.");
        }

        ref byte codeRef = ref MemoryMarshal.GetReference(codes);
        ref float codebookRef = ref MemoryMarshal.GetReference(codebook);
        ref float destinationRef = ref MemoryMarshal.GetReference(destination);
        int length = destination.Length;
        int index = 0;
        int unrolledLimit = length - 4;
        for (; index <= unrolledLimit; index += 4)
        {
            // Every byte code is in [0, 255] and the authenticated codebook has length 256.
            Unsafe.Add(ref destinationRef, index) = scale * Unsafe.Add(ref codebookRef, Unsafe.Add(ref codeRef, index));
            Unsafe.Add(ref destinationRef, index + 1) =
                scale * Unsafe.Add(ref codebookRef, Unsafe.Add(ref codeRef, index + 1));
            Unsafe.Add(ref destinationRef, index + 2) =
                scale * Unsafe.Add(ref codebookRef, Unsafe.Add(ref codeRef, index + 2));
            Unsafe.Add(ref destinationRef, index + 3) =
                scale * Unsafe.Add(ref codebookRef, Unsafe.Add(ref codeRef, index + 3));
        }

        for (; index < length; index++)
        {
            Unsafe.Add(ref destinationRef, index) = scale * Unsafe.Add(ref codebookRef, Unsafe.Add(ref codeRef, index));
        }
    }

    /// <summary>Selects the nearest authenticated code using the precomputed prefix and threshold tables.</summary>
    internal static byte FindNearestCode(float normalized, OptimizerMomentKind momentKind)
    {
        if (normalized >= 1.0F)
        {
            return OptimizerQ8Codebooks.UnitEndpointCode;
        }

        if (!(normalized > -1.0F))
        {
            return 0;
        }

        Q8MomentLookupTable lookup = Q8MomentLookupTable.For(momentKind);
        return LookupFiniteCode(
            normalized,
            ref MemoryMarshal.GetArrayDataReference(lookup.PrefixLowerCodes),
            ref MemoryMarshal.GetArrayDataReference(lookup.Thresholds)
        );
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void EncodeNonzeroBlock(
        ReadOnlySpan<float> logicalMoment,
        float scale,
        Q8MomentLookupTable lookup,
        Span<byte> destinationCodes
    )
    {
        int length = logicalMoment.Length;
        Span<float> normalized = stackalloc float[length];
        NormalizeBlock(logicalMoment, scale, normalized);

        // Every normalized value is finite with |value| <= 1.0F, and each top-16 binary32 prefix
        // spans at most one midpoint threshold, resolving the exact nearest code in one comparison.
        ref float normalizedRef = ref MemoryMarshal.GetReference(normalized);
        ref byte prefixRef = ref MemoryMarshal.GetArrayDataReference(lookup.PrefixLowerCodes);
        ref float thresholdRef = ref MemoryMarshal.GetArrayDataReference(lookup.Thresholds);
        ref byte destinationRef = ref MemoryMarshal.GetReference(destinationCodes);
        int index = 0;
        int unrolledLimit = length - 4;
        for (; index <= unrolledLimit; index += 4)
        {
            Unsafe.Add(ref destinationRef, index) = LookupFiniteCode(
                Unsafe.Add(ref normalizedRef, index),
                ref prefixRef,
                ref thresholdRef
            );
            Unsafe.Add(ref destinationRef, index + 1) = LookupFiniteCode(
                Unsafe.Add(ref normalizedRef, index + 1),
                ref prefixRef,
                ref thresholdRef
            );
            Unsafe.Add(ref destinationRef, index + 2) = LookupFiniteCode(
                Unsafe.Add(ref normalizedRef, index + 2),
                ref prefixRef,
                ref thresholdRef
            );
            Unsafe.Add(ref destinationRef, index + 3) = LookupFiniteCode(
                Unsafe.Add(ref normalizedRef, index + 3),
                ref prefixRef,
                ref thresholdRef
            );
        }

        for (; index < length; index++)
        {
            Unsafe.Add(ref destinationRef, index) = LookupFiniteCode(
                Unsafe.Add(ref normalizedRef, index),
                ref prefixRef,
                ref thresholdRef
            );
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static byte LookupFiniteCode(float normalized, ref byte prefixRef, ref float thresholdRef)
    {
        nuint bucket = BitConverter.SingleToUInt32Bits(normalized) >> 16;
        int lowerCode = Unsafe.Add(ref prefixRef, bucket);
        return (byte)(lowerCode + (normalized > Unsafe.Add(ref thresholdRef, lowerCode) ? 1 : 0));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void NormalizeBlock(ReadOnlySpan<float> logicalMoment, float scale, Span<float> normalized)
    {
        TensorPrimitives.Divide(logicalMoment, scale, normalized[..logicalMoment.Length]);
    }
}

/// <summary>Validates q8 moment blocks and computes the exact maximum magnitude bits via SIMD.</summary>
internal static class Q8MomentBlockValidation
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal static uint ValidateAndGetMaximumMagnitudeBits(
        ReadOnlySpan<float> logicalMoment,
        OptimizerMomentKind momentKind
    )
    {
        bool requireNonNegative = momentKind == OptimizerMomentKind.Second;
        if (
            Vector512.IsHardwareAccelerated
            && logicalMoment.Length >= Vector512<float>.Count
            && TryValidateVector512(logicalMoment, requireNonNegative, out uint max512, out int tail512)
        )
        {
            return ValidateTail(logicalMoment, tail512, max512, momentKind);
        }

        if (
            !Vector512.IsHardwareAccelerated
            && Vector.IsHardwareAccelerated
            && logicalMoment.Length >= Vector<float>.Count
            && TryValidateVector(logicalMoment, requireNonNegative, out uint maxVec, out int tailVec)
        )
        {
            return ValidateTail(logicalMoment, tailVec, maxVec, momentKind);
        }

        return ValidateTail(logicalMoment, 0, 0U, momentKind);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool TryValidateVector512(
        ReadOnlySpan<float> logicalMoment,
        bool requireNonNegative,
        out uint maximum,
        out int processed
    )
    {
        int width = Vector512<float>.Count;
        int limit = logicalMoment.Length - width;
        Vector512<uint> magnitudeMask = Vector512.Create(OptimizerQ8Binary32Arithmetic.MagnitudeMask);
        Vector512<uint> exponentMask = Vector512.Create(OptimizerQ8Binary32Arithmetic.ExponentMask);
        Vector512<uint> signBit = Vector512.Create(OptimizerQ8Binary32Arithmetic.SignBit);
        Vector512<uint> maxMagnitude = Vector512<uint>.Zero;
        ref uint sourceRef = ref Unsafe.As<float, uint>(ref MemoryMarshal.GetReference(logicalMoment));

        int index = 0;
        for (; index <= limit; index += width)
        {
            Vector512<uint> bits = Vector512.LoadUnsafe(ref sourceRef, (nuint)index);
            Vector512<uint> magnitude = bits & magnitudeMask;
            if (
                Vector512.GreaterThanOrEqualAny(magnitude, exponentMask)
                || (requireNonNegative && Vector512.GreaterThanAny(bits, signBit))
            )
            {
                maximum = 0U;
                processed = 0;
                return false;
            }

            maxMagnitude = Vector512.Max(maxMagnitude, magnitude);
        }

        Vector256<uint> max256 = Vector256.Max(maxMagnitude.GetLower(), maxMagnitude.GetUpper());
        Vector128<uint> max128 = Vector128.Max(max256.GetLower(), max256.GetUpper());
        maximum = Math.Max(
            Math.Max(max128.GetElement(0), max128.GetElement(1)),
            Math.Max(max128.GetElement(2), max128.GetElement(3))
        );
        processed = index;
        return true;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static bool TryValidateVector(
        ReadOnlySpan<float> logicalMoment,
        bool requireNonNegative,
        out uint maximum,
        out int processed
    )
    {
        int width = Vector<float>.Count;
        int limit = logicalMoment.Length - width;
        Vector<uint> magnitudeMask = new(OptimizerQ8Binary32Arithmetic.MagnitudeMask);
        Vector<uint> exponentMask = new(OptimizerQ8Binary32Arithmetic.ExponentMask);
        Vector<uint> signBit = new(OptimizerQ8Binary32Arithmetic.SignBit);
        Vector<uint> maxMagnitude = Vector<uint>.Zero;

        int index = 0;
        for (; index <= limit; index += width)
        {
            Vector<uint> bits = Vector.AsVectorUInt32(new Vector<float>(logicalMoment.Slice(index, width)));
            Vector<uint> magnitude = bits & magnitudeMask;
            if (
                Vector.GreaterThanOrEqualAny(magnitude, exponentMask)
                || (requireNonNegative && Vector.GreaterThanAny(bits, signBit))
            )
            {
                maximum = 0U;
                processed = 0;
                return false;
            }

            maxMagnitude = Vector.Max(maxMagnitude, magnitude);
        }

        maximum = 0U;
        for (int lane = 0; lane < Vector<uint>.Count; lane++)
        {
            maximum = Math.Max(maximum, maxMagnitude[lane]);
        }

        processed = index;
        return true;
    }

    private static uint ValidateTail(
        ReadOnlySpan<float> logicalMoment,
        int startIndex,
        uint maximum,
        OptimizerMomentKind momentKind
    )
    {
        for (int index = startIndex; index < logicalMoment.Length; index++)
        {
            maximum = Math.Max(maximum, ValidateScalarElement(logicalMoment[index], momentKind));
        }

        return maximum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static uint ValidateScalarElement(float value, OptimizerMomentKind momentKind)
    {
        uint bits = BitConverter.SingleToUInt32Bits(value);
        uint magnitudeBits = bits & OptimizerQ8Binary32Arithmetic.MagnitudeMask;
        if (!float.IsFinite(value))
        {
            throw new OptimizerException("Logical q8 moment contains a nonfinite value.");
        }

        if (
            momentKind == OptimizerMomentKind.Second
            && (bits & OptimizerQ8Binary32Arithmetic.SignBit) != 0U
            && magnitudeBits != 0U
        )
        {
            throw new OptimizerException("Second-moment entries must be nonnegative.");
        }

        return magnitudeBits;
    }
}
