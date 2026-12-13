using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>One positive committed generation for a block-intermediate slice.</summary>
internal sealed record NeuronResetGenerationEntry
{
    internal NeuronResetGenerationEntry(int blockNumber, int intermediateIndex, int neuronResetGeneration)
    {
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(blockNumber, "block_number");
        NeuronResetGenerationLedgerContract.RequireNonnegativeCoordinate(intermediateIndex, "intermediate_index");
        NeuronResetGenerationLedgerContract.RequireGeneration(neuronResetGeneration);
        BlockNumber = blockNumber;
        IntermediateIndex = intermediateIndex;
        NeuronResetGeneration = neuronResetGeneration;
    }

    internal int BlockNumber { get; }

    internal int IntermediateIndex { get; }

    internal int NeuronResetGeneration { get; }
}

/// <summary>Deeply immutable value carried by the family-shared generation ledger.</summary>
internal sealed class NeuronResetGenerationLedgerValue : IEquatable<NeuronResetGenerationLedgerValue>
{
    private readonly ReadOnlyCollection<NeuronResetGenerationEntry> entries;

    internal NeuronResetGenerationLedgerValue(
        string initializationEventIdentitySha256,
        IReadOnlyList<NeuronResetGenerationEntry>? neuronResetGenerationEntries
    )
    {
        InitializationEventIdentitySha256 = NeuronResetGenerationLedgerContract.RequireInitializationIdentity(
            initializationEventIdentitySha256
        );
        entries = CaptureEntries(neuronResetGenerationEntries);
    }

    internal string InitializationEventIdentitySha256 { get; }

    internal IReadOnlyList<NeuronResetGenerationEntry> NeuronResetGenerationEntries => entries;

    public bool Equals(NeuronResetGenerationLedgerValue? other)
    {
        if (ReferenceEquals(this, other))
        {
            return true;
        }

        if (
            other is null
            || !string.Equals(
                InitializationEventIdentitySha256,
                other.InitializationEventIdentitySha256,
                StringComparison.Ordinal
            )
            || entries.Count != other.entries.Count
        )
        {
            return false;
        }

        for (int entryIndex = 0; entryIndex < entries.Count; entryIndex++)
        {
            if (entries[entryIndex] != other.entries[entryIndex])
            {
                return false;
            }
        }

        return true;
    }

    public override bool Equals(object? value)
    {
        return value is NeuronResetGenerationLedgerValue other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(InitializationEventIdentitySha256, StringComparer.Ordinal);
        foreach (NeuronResetGenerationEntry entry in entries)
        {
            hash.Add(entry);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(NeuronResetGenerationLedgerValue? left, NeuronResetGenerationLedgerValue? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(NeuronResetGenerationLedgerValue? left, NeuronResetGenerationLedgerValue? right)
    {
        return !(left == right);
    }

    private static ReadOnlyCollection<NeuronResetGenerationEntry> CaptureEntries(
        IReadOnlyList<NeuronResetGenerationEntry>? sourceEntries
    )
    {
        if (sourceEntries is null)
        {
            throw new OptimizerException("neuron_reset_generation_entries must be a complete entry sequence.");
        }

        NeuronResetGenerationEntry[] captured = new NeuronResetGenerationEntry[sourceEntries.Count];
        for (int entryIndex = 0; entryIndex < captured.Length; entryIndex++)
        {
            NeuronResetGenerationEntry entry = sourceEntries[entryIndex]
                ?? throw new OptimizerException("neuron_reset_generation_entries must contain complete entry records.");

            captured[entryIndex] = entry;
            if (entryIndex > 0 && !IsStrictlyAfter(captured[entryIndex - 1], entry))
            {
                throw new OptimizerException("neuron_reset_generation_entries must be numerically sorted and unique.");
            }
        }

        return Array.AsReadOnly(captured);
    }

    private static bool IsStrictlyAfter(NeuronResetGenerationEntry prior, NeuronResetGenerationEntry candidate)
    {
        return candidate.BlockNumber > prior.BlockNumber
            || (candidate.BlockNumber == prior.BlockNumber && candidate.IntermediateIndex > prior.IntermediateIndex);
    }
}

/// <summary>Closed scalar domain for the generation-ledger representation.</summary>
internal static class NeuronResetGenerationLedgerContract
{
    // PRNG-001: floor(2^60 / 38,400,000,256) complete reset generations.
    internal const int MaximumGeneration = 30_023_997;

    internal static string RequireInitializationIdentity(string? value)
    {
        if (!HexDigestFormat.IsLowerSha256(value))
        {
            throw InvalidInitializationIdentity();
        }

        return value;
    }

    internal static void RequireGeneration(int value)
    {
        if (value is < 1 or > MaximumGeneration)
        {
            throw new OptimizerException("neuron_reset_generation must be an integer in [1,30023997].");
        }
    }

    internal static void RequireNonnegativeCoordinate(int value, string role)
    {
        if (value < 0)
        {
            throw new OptimizerException($"{role} must be a nonnegative integer.");
        }
    }

    private static OptimizerException InvalidInitializationIdentity()
    {
        return new OptimizerException("initialization_event_identity_sha256 must be a 64-character lowercase SHA-256.");
    }
}
