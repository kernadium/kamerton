using System;
using Kamerton.RandomNumberGeneration;
using FamilyPrng = Kamerton.RandomNumberGeneration.RandomNumberGeneration;

namespace Kamerton.Educational.RandomNumberGeneration;

/// <summary>dotnet_educational-owned address selection and bounded traversal for initialization normals.</summary>
internal static class NormalSampler
{
    internal const uint MaximumAttemptCount = NormalSamplerAddressing.MaximumAttemptCount;

    internal static (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) Address(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    ) => NormalSamplerAddressing.Address(randomMatrixOrdinal, elementIndex, samplerAttempt);

    internal static float Convert(ulong key, ulong randomMatrixOrdinal, ulong elementIndex, INormalMath normalMath)
    {
        return Convert(key, randomMatrixOrdinal, elementIndex, normalMath, new PhiloxNormalWordSource());
    }

    internal static float Convert<WordSource>(
        ulong key,
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        INormalMath normalMath,
        WordSource wordSource
    )
        where WordSource : INormalWordSource
    {
        ArgumentNullException.ThrowIfNull(normalMath);
        if (wordSource is null)
        {
            throw new ArgumentNullException(nameof(wordSource));
        }

        NormalSamplerAddressing.ValidateRandomMatrixOrdinal(randomMatrixOrdinal);
        for (uint samplerAttempt = 0U; samplerAttempt < MaximumAttemptCount; samplerAttempt++)
        {
            (ulong streamId, ulong blockCounter, int firstLane, int secondLane) = Address(
                randomMatrixOrdinal,
                elementIndex,
                samplerAttempt
            );
            RandomStream stream = FamilyPrng.ConstructStream(streamId, key);
            uint firstWord = wordSource.Read(stream, blockCounter, firstLane);
            uint secondWord = wordSource.Read(stream, blockCounter, secondLane);
            float? accepted = NormalWordPairConversion.Convert(firstWord, secondWord, normalMath);
            if (accepted is float value)
            {
                return value;
            }
        }

        throw new NormalSamplerWindowExhaustedException();
    }

    internal interface INormalWordSource
    {
        uint Read(RandomStream stream, ulong blockCounter, int lane);
    }

    private readonly struct PhiloxNormalWordSource : INormalWordSource
    {
        uint INormalWordSource.Read(RandomStream stream, ulong blockCounter, int lane)
        {
            return FamilyPrng.WordAt(stream, blockCounter, lane);
        }
    }
}
