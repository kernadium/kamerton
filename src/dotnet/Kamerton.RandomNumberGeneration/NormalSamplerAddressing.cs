namespace Kamerton.RandomNumberGeneration;

/// <summary>PRNG-001 address selection and validation for initialization normals.</summary>
internal static class NormalSamplerAddressing
{
    internal const ulong NormalStreamBase = 0x1800_0000_0000_0000UL;
    internal const ulong NormalStreamMaximum = 0x1800_0008_F0D1_80FFUL;
    internal const ulong NormalStreamsPerMatrix = 128UL;
    internal const ulong MaximumRandomMatrixOrdinal = 300_000_001UL;
    internal const uint MaximumAttemptCount = 256U;

    internal static (ulong StreamId, ulong BlockCounter, int FirstLane, int SecondLane) Address(
        ulong randomMatrixOrdinal,
        ulong elementIndex,
        uint samplerAttempt
    )
    {
        ValidateRandomMatrixOrdinal(randomMatrixOrdinal);
        if (samplerAttempt >= MaximumAttemptCount)
        {
            throw new RandomInputException(
                "Sampler attempt is outside the PRNG-001 normal window.",
                nameof(samplerAttempt)
            );
        }

        ulong streamId = checked(
            NormalStreamBase + (randomMatrixOrdinal * NormalStreamsPerMatrix) + (samplerAttempt / 2U)
        );
        if (streamId > NormalStreamMaximum)
        {
            throw new RandomInputException(
                "Normal stream mapping is outside its registered range.",
                nameof(randomMatrixOrdinal)
            );
        }

        int firstLane = checked((int)(2U * (samplerAttempt % 2U)));
        return (streamId, elementIndex, firstLane, firstLane + 1);
    }

    internal static void ValidateRandomMatrixOrdinal(ulong randomMatrixOrdinal)
    {
        if (randomMatrixOrdinal > MaximumRandomMatrixOrdinal)
        {
            throw new RandomInputException(
                "Random matrix ordinal is outside the PRNG-001 normal domain.",
                nameof(randomMatrixOrdinal)
            );
        }
    }
}
