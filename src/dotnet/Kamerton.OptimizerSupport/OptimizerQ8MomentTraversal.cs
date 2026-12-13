using System;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.Contracts.V1.OptimizerArtifacts;

namespace Kamerton.OptimizerSupport;

/// <summary>Shared tensor-local q8 traversal, with each distinct arithmetic/search law engine-owned.</summary>
internal static class OptimizerQ8MomentTraversal
{
    // IEEE 754 binary32: clearing the sign bit preserves the exact magnitude bits.
    private const uint MagnitudeMask = 0x7fff_ffffU;

    /// <summary>Checks the exact logical moment shape before either engine allocates codes.</summary>
    internal static void RequireLogicalMomentShape(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment
    )
    {
        ArgumentNullException.ThrowIfNull(descriptor);
        RequireMomentKind(momentKind);
        int expectedLength = OptimizerArrayAllocation.RequireLength(descriptor.Shape.ElementCount, "logical q8 moment");
        if (logicalMoment.Length != expectedLength)
        {
            throw new OptimizerException("Logical q8 moment length does not match its parameter shape.");
        }

        OptimizerQ8Codebooks.EnsureAuthenticated();
    }

    /// <summary>Allocates and captures codes after the engine's own pre-allocation validation.</summary>
    internal static BlockwiseQ8MomentStorage EncodeValidatedMoment<TCodec>(
        IParameterShape descriptor,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment
    )
        where TCodec : struct, IOptimizerQ8BlockEncoder
    {
        byte[] codes = OptimizerArrayAllocation.Allocate<byte>(descriptor.Shape.ElementCount, "moment code");
        float[] scales = OptimizerArrayAllocation.Allocate<float>(
            OptimizerMomentShape.GetScaleCount(descriptor.Shape),
            "moment scale"
        );
        EncodeBlocks<TCodec>(logicalMoment, momentKind, codes, scales);
        return BlockwiseQ8MomentStorage.CreateAuthenticated(descriptor, momentKind, codes, scales);
    }

    internal static void RequireBlockShape(
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        ReadOnlySpan<byte> destinationCodes
    )
    {
        RequireMomentKind(momentKind);
        int blockSize = checked((int)OptimizerMomentShape.BlockSize);
        if (
            logicalMoment.IsEmpty
            || logicalMoment.Length > blockSize
            || destinationCodes.Length != logicalMoment.Length
        )
        {
            throw new OptimizerException("Logical q8 block and code destination must have the same length in [1,256].");
        }

        OptimizerQ8Codebooks.EnsureAuthenticated();
    }

    /// <summary>Uses the engine-derived maximum magnitude and its exact divide/search functions.</summary>
    internal static float EncodeBlockFromScale<TArithmetic, TSearch>(
        uint scaleBits,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> logicalMoment,
        Span<byte> destinationCodes
    )
        where TArithmetic : struct, IOptimizerQ8Binary32Arithmetic
        where TSearch : struct, IOptimizerQ8NearestCodeSearch
    {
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
        // q = nearest_code(round_fp32(value / scale)); both operations remain engine-owned.
        EncodeNonzeroBlock<TArithmetic, TSearch>(
            logicalMoment,
            scale,
            momentKind,
            Codebook(momentKind),
            destinationCodes
        );
        return scale;
    }

    /// <summary>Decodes each value as round_fp32(block_scale * codebook[code]).</summary>
    internal static float[] Decode<TArithmetic>(BlockwiseQ8MomentStorage storage)
        where TArithmetic : struct, IOptimizerQ8Binary32Arithmetic
    {
        ArgumentNullException.ThrowIfNull(storage);
        float[] logicalMoment = OptimizerArrayAllocation.Allocate<float>(
            storage.Shape.ElementCount,
            "decoded logical moment"
        );
        int blockSize = checked((int)OptimizerMomentShape.BlockSize);
        for (int blockNumber = 0; blockNumber < storage.Scales.Length; blockNumber++)
        {
            int start = checked(blockNumber * blockSize);
            int length = Math.Min(blockSize, logicalMoment.Length - start);
            DecodeBlock<TArithmetic>(storage, blockNumber, logicalMoment.AsSpan(start, length));
        }

        return logicalMoment;
    }

    /// <summary>Validates block decode arguments and returns the block codes, scale, and codebook.</summary>
    internal static ReadOnlySpan<byte> RequireDecodeBlock(
        BlockwiseQ8MomentStorage storage,
        int blockNumber,
        int destinationLength,
        out float scale,
        out ReadOnlySpan<float> codebook
    )
    {
        ArgumentNullException.ThrowIfNull(storage);
        ArgumentOutOfRangeException.ThrowIfNegative(blockNumber);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(blockNumber, storage.Scales.Length);
        OptimizerQ8Codebooks.EnsureAuthenticated();
        int blockSize = checked((int)OptimizerMomentShape.BlockSize);
        int start = checked(blockNumber * blockSize);
        int expectedLength = Math.Min(blockSize, storage.Codes.Length - start);
        if (destinationLength != expectedLength)
        {
            throw new OptimizerException(
                "Decoded q8 block destination must equal the exact tensor-local block length."
            );
        }

        scale = storage.Scales[blockNumber];
        codebook = Codebook(storage.MomentKind);
        return storage.Codes.Slice(start, expectedLength);
    }

    /// <summary>For this tensor-local block, value = round_fp32(scale * codebook[code]).</summary>
    internal static void DecodeBlock<TArithmetic>(
        BlockwiseQ8MomentStorage storage,
        int blockNumber,
        Span<float> destination
    )
        where TArithmetic : struct, IOptimizerQ8Binary32Arithmetic
    {
        ReadOnlySpan<byte> codes = RequireDecodeBlock(
            storage,
            blockNumber,
            destination.Length,
            out float scale,
            out ReadOnlySpan<float> codebook
        );
        for (int elementOffset = 0; elementOffset < destination.Length; elementOffset++)
        {
            destination[elementOffset] = TArithmetic.MultiplyRoundToEven(scale, codebook[codes[elementOffset]]);
        }
    }

    private static void EncodeBlocks<TCodec>(
        ReadOnlySpan<float> logicalMoment,
        OptimizerMomentKind momentKind,
        Span<byte> codes,
        Span<float> scales
    )
        where TCodec : struct, IOptimizerQ8BlockEncoder
    {
        int blockSize = checked((int)OptimizerMomentShape.BlockSize);
        for (int blockNumber = 0; blockNumber < scales.Length; blockNumber++)
        {
            int start = checked(blockNumber * blockSize);
            int length = Math.Min(blockSize, logicalMoment.Length - start);
            ReadOnlySpan<float> block = logicalMoment.Slice(start, length);
            Span<byte> blockCodes = codes.Slice(start, length);
            scales[blockNumber] = TCodec.EncodeBlock(momentKind, block, blockCodes);
        }
    }

    private static void EncodeNonzeroBlock<TArithmetic, TSearch>(
        ReadOnlySpan<float> block,
        float scale,
        OptimizerMomentKind momentKind,
        ReadOnlySpan<float> codebook,
        Span<byte> codes
    )
        where TArithmetic : struct, IOptimizerQ8Binary32Arithmetic
        where TSearch : struct, IOptimizerQ8NearestCodeSearch
    {
        for (int elementOffset = 0; elementOffset < block.Length; elementOffset++)
        {
            float value = block[elementOffset];
            uint valueBits = BitConverter.SingleToUInt32Bits(value);
            if (momentKind == OptimizerMomentKind.First && (valueBits & MagnitudeMask) == 0U)
            {
                codes[elementOffset] = OptimizerQ8Codebooks.SignedZeroCode;
                continue;
            }

            float normalized = TArithmetic.DivideRoundToEven(value, scale);
            codes[elementOffset] = TSearch.FindNearestCode(normalized, codebook);
        }
    }

    internal static ReadOnlySpan<float> Codebook(OptimizerMomentKind momentKind)
    {
        return momentKind switch
        {
            OptimizerMomentKind.First => OptimizerQ8Codebooks.SignedFirstMomentTable,
            OptimizerMomentKind.Second => OptimizerQ8Codebooks.UnsignedSecondMomentTable,
            _ => throw new OptimizerException("Moment kind is outside the closed Adam registry."),
        };
    }

    private static void RequireMomentKind(OptimizerMomentKind momentKind)
    {
        _ = Codebook(momentKind);
    }
}
