namespace Kamerton.RandomNumberGeneration;

internal sealed class RandomStream
{
    private RandomStream(ulong streamId, ulong seed)
    {
        StreamId = streamId;
        Seed = seed;
    }

    internal ulong Seed { get; }

    internal ulong StreamId { get; }

    internal static RandomStream Create(ulong streamId, ulong seed)
    {
        return RandomStreamRegistry.IsAssigned(streamId)
            ? new RandomStream(streamId, seed)
            : throw new RandomInputException("Stream ID is not assigned by PRNG-001 or SCEN-001.", nameof(streamId));
    }
}

internal static class RandomStreamRegistry
{
    // Contract: PRNG-001 and SCEN-001 fix these numeric assignments. Changing any
    // boundary or ordinal changes generated assets and requires a protected contract event.
    private const ulong ParameterUniformStreamBase = 0x1000_0000_0000_0000UL;
    private const ulong ParameterUniformStreamMaximum = ParameterUniformStreamBase + 300_000_001UL;
    private const ulong NormalStreamBase = 0x1800_0000_0000_0000UL;
    private const ulong NormalStreamMaximum = 0x1800_0008_F0D1_80FFUL;
    private const ulong InputStreamBase = 0x2000_0000_0000_0000UL;
    private const ulong InputStreamThree = InputStreamBase + 3UL;
    private const ulong InputStreamFour = InputStreamBase + 4UL;
    private const ulong InputStreamSix = InputStreamBase + 6UL;
    private const ulong TargetStreamBase = 0x3000_0000_0000_0000UL;
    private const ulong TargetStreamOne = TargetStreamBase + 1UL;
    private const ulong TargetStreamThree = TargetStreamBase + 3UL;
    private const ulong TargetStreamFour = TargetStreamBase + 4UL;
    private const ulong TargetStreamSix = TargetStreamBase + 6UL;
    private const ulong NeuronResetStreamBase = 0x4000_0000_0000_0000UL;
    private const ulong NeuronResetStreamMaximum = 0x4FFF_FFFD_2D8C_BCFFUL;
    private const ulong CaseGenerationStreamBase = 0x5000_0000_0000_0000UL;

    internal static bool IsAssigned(ulong streamId)
    {
        return IsInRange(streamId, ParameterUniformStreamBase, ParameterUniformStreamMaximum)
            || IsInRange(streamId, NormalStreamBase, NormalStreamMaximum)
            || IsAssignedInput(streamId)
            || IsAssignedTarget(streamId)
            || IsInRange(streamId, NeuronResetStreamBase, NeuronResetStreamMaximum)
            || IsInRange(streamId, CaseGenerationStreamBase, CaseGenerationStreamBase + 6UL);
    }

    private static bool IsAssignedInput(ulong streamId)
    {
        return streamId is InputStreamBase or InputStreamThree or InputStreamFour or InputStreamSix;
    }

    private static bool IsAssignedTarget(ulong streamId)
    {
        return streamId
            is TargetStreamBase
                or TargetStreamOne
                or TargetStreamThree
                or TargetStreamFour
                or TargetStreamSix;
    }

    private static bool IsInRange(ulong value, ulong minimum, ulong maximum)
    {
        return value >= minimum && value <= maximum;
    }
}
