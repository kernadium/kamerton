using System;
using Kamerton.RandomNumberGeneration;
using FamilyPrng = Kamerton.RandomNumberGeneration.RandomNumberGeneration;

namespace Kamerton.Educational.RandomNumberGeneration;

/// <summary>Maps and converts the explicit PRNG-001 neuron-reset domain.</summary>
internal static class NeuronResetNormalSampler
{
    // Contract: PRNG-001 reserves the complete 0x4 stream domain for explicit
    // neuron-reset material. Two lane-paired attempts share each of 128 streams per matrix.
    private const ulong ResetStreamBase = 0x4000_0000_0000_0000UL;
    private const ulong ResetStreamMaximum = 0x4FFF_FFFD_2D8C_BC7FUL;
    private const ulong NormalStreamsPerMatrix = 128UL;
    private const ulong RandomMatrixOrdinalMaximum = 300_000_000UL;
    private const ulong RandomMatrixOrdinalRadix = 300_000_002UL;
    private const int GenerationMaximum = 30_023_997;
    private const ulong BlockCounterMaximum = 4_611_686_014_132_420_608UL;
    private const uint MaximumAttemptCount = 256U;

    internal static (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) Address(
        int neuronResetGeneration,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    )
    {
        ValidateGeneration(neuronResetGeneration);
        ValidateRandomMatrixOrdinal(randomMatrixOrdinal);
        if (elementIndex > BlockCounterMaximum)
        {
            throw new RandomInputException(
                "Element index is outside the PRNG-001 neuron-reset domain.",
                nameof(elementIndex)
            );
        }

        if (samplerAttempt >= MaximumAttemptCount)
        {
            throw new RandomInputException(
                "Sampler attempt is outside the PRNG-001 neuron-reset window.",
                nameof(samplerAttempt)
            );
        }

        ulong generationOrdinal = checked(
            (checked((ulong)(neuronResetGeneration - 1)) * RandomMatrixOrdinalRadix) + randomMatrixOrdinal
        );
        ulong streamId = checked(
            ResetStreamBase + (generationOrdinal * NormalStreamsPerMatrix) + (samplerAttempt / 2U)
        );
        if (streamId > ResetStreamMaximum)
        {
            throw new RandomInputException(
                "Neuron-reset stream mapping is outside its registered range.",
                nameof(neuronResetGeneration)
            );
        }

        int firstLane = checked((int)(2U * (samplerAttempt % 2U)));
        return (streamId, elementIndex, firstLane, firstLane + 1);
    }

    internal static float Convert(
        ulong key,
        int neuronResetGeneration,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        INormalMath normalMath
    )
    {
        ArgumentNullException.ThrowIfNull(normalMath);
        for (uint samplerAttempt = 0U; samplerAttempt < MaximumAttemptCount; samplerAttempt++)
        {
            (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = Address(
                neuronResetGeneration,
                randomMatrixOrdinal,
                elementIndex,
                samplerAttempt
            );
            RandomStream stream = FamilyPrng.ConstructStream(streamId, key);
            float? accepted = NormalWordPairConversion.Convert(
                FamilyPrng.WordAt(stream, blockCounter, firstLane),
                FamilyPrng.WordAt(stream, blockCounter, secondLane),
                normalMath
            );
            if (accepted is float value)
            {
                return value;
            }
        }

        throw new NormalSamplerWindowExhaustedException();
    }

    private static void ValidateGeneration(int neuronResetGeneration)
    {
        if (neuronResetGeneration is < 1 or > GenerationMaximum)
        {
            throw new RandomInputException(
                "Neuron-reset generation is outside the complete PRNG-001 domain.",
                nameof(neuronResetGeneration)
            );
        }
    }

    private static void ValidateRandomMatrixOrdinal(ulong randomMatrixOrdinal)
    {
        if (randomMatrixOrdinal is < 1UL or > RandomMatrixOrdinalMaximum)
        {
            throw new RandomInputException(
                "Random matrix ordinal is outside the explicit PRNG-001 neuron-reset domain.",
                nameof(randomMatrixOrdinal)
            );
        }
    }
}
