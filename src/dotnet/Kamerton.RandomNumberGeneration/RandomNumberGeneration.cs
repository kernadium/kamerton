using System;

namespace Kamerton.RandomNumberGeneration;

/// <summary>Pure PRNG-001 random-access words and full24 conversion.</summary>
internal static class RandomNumberGeneration
{
    // Contract: PRNG-001 defines a 66-bit word-offset domain over u64 counters and
    // four lanes. Changing this bound changes random-access identity.
    private static readonly UInt128 WordOffsetMaximum = (UInt128.One << 66) - UInt128.One;

    // Contract: full24 discards exactly eight low bits and multiplies by exactly 2^-24.
    private const int UniformDiscardBitCount = 8;
    private const float UniformScale = 5.960_464_477_539_062_5E-08F;

    internal static RandomStream ConstructStream(ulong streamId, ulong seed)
    {
        return RandomStream.Create(streamId, seed);
    }

    internal static uint[] GenerateWords(RandomStream stream, UInt128 wordOffset, UInt128 wordCount)
    {
        ArgumentNullException.ThrowIfNull(stream);
        int outputLength = ValidateWordRange(wordOffset, wordCount);
        uint[] output = new uint[outputLength];
        for (int relativeIndex = 0; relativeIndex < output.Length; relativeIndex++)
        {
            UInt128 absoluteOffset = checked(wordOffset + (UInt128)(uint)relativeIndex);
            ulong blockCounter = checked((ulong)(absoluteOffset >> 2));
            int lane = checked((int)(absoluteOffset & 3U));
            output[relativeIndex] = WordAt(stream, blockCounter, lane);
        }

        return output;
    }

    internal static float UniformFraction(uint word)
    {
        return (word >> UniformDiscardBitCount) * UniformScale;
    }

    private static int ValidateWordRange(UInt128 wordOffset, UInt128 wordCount)
    {
        if (wordCount > UInt128.MaxValue - wordOffset)
        {
            throw new RandomInputException(
                "Word-range addition overflows unsigned 128-bit arithmetic.",
                nameof(wordCount)
            );
        }

        ValidateWordOffset(wordOffset);
        return wordCount != UInt128.Zero && checked(wordOffset + wordCount - UInt128.One) > WordOffsetMaximum
            ? throw new RandomInputException("Word range extends beyond the PRNG-001 66-bit domain.", nameof(wordCount))
            : ValidateOutputLength(wordCount);
    }

    private static int ValidateOutputLength(UInt128 wordCount)
    {
        // Runtime query: Array.MaxLength is the BCL's actual representable element-count ceiling.
        // Passing it does not promise that the host has enough currently available memory.
        return wordCount <= (UInt128)Array.MaxLength
            ? checked((int)wordCount)
            : throw new RandomInputException(
                "Word count cannot be represented by one managed array on this runtime.",
                nameof(wordCount)
            );
    }

    private static void ValidateWordOffset(UInt128 wordOffset)
    {
        if (wordOffset > WordOffsetMaximum)
        {
            throw new RandomInputException("Word offset is outside the PRNG-001 66-bit domain.", nameof(wordOffset));
        }
    }

    internal static uint WordAt(RandomStream stream, ulong blockCounter, int lane)
    {
        PhiloxCounter counter = new(
            unchecked((uint)blockCounter),
            unchecked((uint)(blockCounter >> 32)),
            unchecked((uint)stream.StreamId),
            unchecked((uint)(stream.StreamId >> 32))
        );
        PhiloxKey key = new(unchecked((uint)stream.Seed), unchecked((uint)(stream.Seed >> 32)));
        return Philox4x32.Generate(counter, key).WordAt(lane);
    }
}
