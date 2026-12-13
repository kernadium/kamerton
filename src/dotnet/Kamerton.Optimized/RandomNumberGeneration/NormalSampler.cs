using System;
using Kamerton.RandomNumberGeneration;
using FamilyPrng = Kamerton.RandomNumberGeneration.RandomNumberGeneration;

namespace Kamerton.Optimized.RandomNumberGeneration;

/// <summary>dotnet_optimized-owned address selection and bounded traversal for initialization normals.</summary>
internal static class NormalSampler
{
    // PRNG-001 reserves 128 streams per random matrix. Each stream carries two lane-paired
    // attempts, while each logical element owns its complete u64 block-counter coordinate.
    private const ulong ResetStreamBase = 0x4000_0000_0000_0000UL;
    private const ulong ResetStreamMaximum = 0x4FFF_FFFD_2D8C_BC7FUL;
    private const ulong ResetMatrixRadix = 300_000_002UL;
    private const int MaximumResetGeneration = 30_023_997;
    private const ulong MaximumResetElementIndex = 4_611_686_014_132_420_608UL;

    internal static (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) Address(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    ) => NormalSamplerAddressing.Address(randomMatrixOrdinal, elementIndex, samplerAttempt);

    internal static float Convert(ulong key, ulong randomMatrixOrdinal, ulong elementIndex, INormalMath normalMath)
    {
        ArgumentNullException.ThrowIfNull(normalMath);
        // Validate the complete window once, then traverse its fixed lane pairs.
        (ulong lastStream, _, _, _) = Address(
            randomMatrixOrdinal,
            elementIndex,
            NormalSamplerAddressing.MaximumAttemptCount - 1U
        );
        return ConvertWindow(
            key,
            lastStream - (NormalSamplerAddressing.NormalStreamsPerMatrix - 1UL),
            elementIndex,
            normalMath
        );
    }

    internal static (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) ResetAddress(
        int generation,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    )
    {
        if (generation is < 1 or > MaximumResetGeneration)
        {
            throw new RandomInputException("Reset generation is outside PRNG-001.", nameof(generation));
        }

        if (randomMatrixOrdinal is < 1UL or > 300_000_000UL)
        {
            throw new RandomInputException("Reset matrix ordinal is outside PRNG-001.", nameof(randomMatrixOrdinal));
        }

        if (elementIndex > MaximumResetElementIndex)
        {
            throw new RandomInputException("Reset element index is outside PRNG-001.", nameof(elementIndex));
        }

        if (samplerAttempt >= NormalSamplerAddressing.MaximumAttemptCount)
        {
            throw new RandomInputException("Reset attempt is outside PRNG-001.", nameof(samplerAttempt));
        }

        ulong generationMatrix = checked(((ulong)(generation - 1) * ResetMatrixRadix) + randomMatrixOrdinal);
        ulong streamId = checked(
            ResetStreamBase
            + (generationMatrix * NormalSamplerAddressing.NormalStreamsPerMatrix)
            + (samplerAttempt / 2U)
        );
        if (streamId > ResetStreamMaximum)
        {
            throw new RandomInputException("Reset stream exceeds the reserved domain.", nameof(generation));
        }

        int firstLane = checked((int)(2U * (samplerAttempt % 2U)));
        return (streamId, elementIndex, firstLane, firstLane + 1);
    }

    internal static float ConvertReset(
        ulong key,
        int generation,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        INormalMath normalMath
    )
    {
        ArgumentNullException.ThrowIfNull(normalMath);
        (ulong lastStream, _, _, _) = ResetAddress(
            generation,
            randomMatrixOrdinal,
            elementIndex,
            NormalSamplerAddressing.MaximumAttemptCount - 1U
        );
        return ConvertWindow(
            key,
            lastStream - (NormalSamplerAddressing.NormalStreamsPerMatrix - 1UL),
            elementIndex,
            normalMath
        );
    }

    private static float ConvertWindow(ulong key, ulong firstStreamId, ulong elementIndex, INormalMath normalMath)
    {
        for (uint samplerAttempt = 0U; samplerAttempt < NormalSamplerAddressing.MaximumAttemptCount; samplerAttempt++)
        {
            RandomStream stream = FamilyPrng.ConstructStream(checked(firstStreamId + (samplerAttempt / 2U)), key);
            int firstLane = checked((int)(2U * (samplerAttempt % 2U)));
            float? accepted = NormalWordPairConversion.Convert(
                FamilyPrng.WordAt(stream, elementIndex, firstLane),
                FamilyPrng.WordAt(stream, elementIndex, firstLane + 1),
                normalMath
            );
            if (accepted is float value)
            {
                return value;
            }
        }

        throw new NormalSamplerWindowExhaustedException();
    }
}
