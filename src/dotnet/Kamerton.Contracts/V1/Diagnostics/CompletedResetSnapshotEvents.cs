using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>One sparse reset-generation entry represented without optimizer-owned types.</summary>
internal sealed record CompletedResetLedgerEntrySnapshot(int BlockNumber, int IntermediateIndex, int ResetGeneration);

/// <summary>Schema fields plus authenticated canonical ledger bytes.</summary>
internal sealed class CompletedResetLedgerSnapshot : IEquatable<CompletedResetLedgerSnapshot>
{
    private readonly ReadOnlyCollection<byte> canonicalPayload;
    private readonly ReadOnlyCollection<CompletedResetLedgerEntrySnapshot> entries;

    internal CompletedResetLedgerSnapshot(
        string initializationIdentitySha256,
        IReadOnlyList<CompletedResetLedgerEntrySnapshot> entries,
        ReadOnlySpan<byte> canonicalPayload,
        string payloadSha256
    )
    {
        InitializationIdentitySha256 = initializationIdentitySha256
            ?? throw new ArgumentNullException(nameof(initializationIdentitySha256));
        ArgumentNullException.ThrowIfNull(entries);
        this.entries = Array.AsReadOnly(
            CompletedResetSnapshotValidation.Capture(entries, "Reset ledger entry is missing.")
        );
        this.canonicalPayload = Array.AsReadOnly(canonicalPayload.ToArray());
        PayloadSha256 = payloadSha256 ?? throw new ArgumentNullException(nameof(payloadSha256));
    }

    internal IReadOnlyList<byte> CanonicalPayload => canonicalPayload;

    internal IReadOnlyList<CompletedResetLedgerEntrySnapshot> Entries => entries;

    internal string InitializationIdentitySha256 { get; }

    internal string PayloadSha256 { get; }

    public bool Equals(CompletedResetLedgerSnapshot? other)
    {
        return other is not null
            && string.Equals(InitializationIdentitySha256, other.InitializationIdentitySha256, StringComparison.Ordinal)
            && string.Equals(PayloadSha256, other.PayloadSha256, StringComparison.Ordinal)
            && entries.SequenceEqual(other.entries)
            && canonicalPayload.SequenceEqual(other.canonicalPayload);
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetLedgerSnapshot other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(InitializationIdentitySha256, StringComparer.Ordinal);
        hash.Add(PayloadSha256, StringComparer.Ordinal);
        foreach (CompletedResetLedgerEntrySnapshot entry in entries)
        {
            hash.Add(entry);
        }

        foreach (byte value in canonicalPayload)
        {
            hash.Add(value);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetLedgerSnapshot? left, CompletedResetLedgerSnapshot? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetLedgerSnapshot? left, CompletedResetLedgerSnapshot? right)
    {
        return !(left == right);
    }
}

/// <summary>One replayable event slice represented without optimizer-owned types.</summary>
internal sealed record CompletedResetEventSliceSnapshot(
    int BlockNumber,
    int IntermediateIndex,
    ulong UpdateCohortOrdinal,
    int ResetGeneration,
    string UpProjectionRowSha256,
    string GateProjectionRowSha256,
    string DownProjectionColumnSha256
);

/// <summary>Schema fields plus authenticated canonical event bytes.</summary>
internal sealed class CompletedResetEventSnapshot : IEquatable<CompletedResetEventSnapshot>
{
    private readonly ReadOnlyCollection<byte> canonicalPayload;
    private readonly ReadOnlyCollection<CompletedResetEventSliceSnapshot> selectedSlices;

    internal CompletedResetEventSnapshot(
        string actionIdentitySha256,
        string initializationIdentitySha256,
        string? policyIdentitySha256,
        string parameterSeed,
        string optimizerVariantId,
        IReadOnlyList<CompletedResetEventSliceSnapshot> selectedSlices,
        string preParameterGenerationId,
        string postParameterGenerationId,
        string preLedgerSha256,
        string postLedgerSha256,
        ReadOnlySpan<byte> canonicalPayload,
        string payloadSha256
    )
    {
        ActionIdentitySha256 = actionIdentitySha256;
        InitializationIdentitySha256 = initializationIdentitySha256;
        PolicyIdentitySha256 = policyIdentitySha256;
        ParameterSeed = parameterSeed;
        OptimizerVariantId = optimizerVariantId;
        ArgumentNullException.ThrowIfNull(selectedSlices);
        this.selectedSlices = Array.AsReadOnly(
            CompletedResetSnapshotValidation.Capture(selectedSlices, "Reset event slice is missing.")
        );
        PreParameterGenerationId = preParameterGenerationId;
        PostParameterGenerationId = postParameterGenerationId;
        PreLedgerSha256 = preLedgerSha256;
        PostLedgerSha256 = postLedgerSha256;
        this.canonicalPayload = Array.AsReadOnly(canonicalPayload.ToArray());
        PayloadSha256 = payloadSha256;
    }

    internal string ActionIdentitySha256 { get; }
    internal IReadOnlyList<byte> CanonicalPayload => canonicalPayload;
    internal string InitializationIdentitySha256 { get; }
    internal string OptimizerVariantId { get; }
    internal string ParameterSeed { get; }
    internal string PayloadSha256 { get; }
    internal string? PolicyIdentitySha256 { get; }
    internal string PostLedgerSha256 { get; }
    internal string PostParameterGenerationId { get; }
    internal string PreLedgerSha256 { get; }
    internal string PreParameterGenerationId { get; }
    internal IReadOnlyList<CompletedResetEventSliceSnapshot> SelectedSlices => selectedSlices;

    public bool Equals(CompletedResetEventSnapshot? other)
    {
        return ReferenceEquals(this, other)
            || (
                other is not null
                && HasEqualAuthority(other)
                && HasEqualGenerationState(other)
                && selectedSlices.SequenceEqual(other.selectedSlices)
                && canonicalPayload.SequenceEqual(other.canonicalPayload)
            );
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetEventSnapshot other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(ActionIdentitySha256, StringComparer.Ordinal);
        hash.Add(InitializationIdentitySha256, StringComparer.Ordinal);
        hash.Add(PolicyIdentitySha256, StringComparer.Ordinal);
        hash.Add(ParameterSeed, StringComparer.Ordinal);
        hash.Add(OptimizerVariantId, StringComparer.Ordinal);
        hash.Add(PreParameterGenerationId, StringComparer.Ordinal);
        hash.Add(PostParameterGenerationId, StringComparer.Ordinal);
        hash.Add(PreLedgerSha256, StringComparer.Ordinal);
        hash.Add(PostLedgerSha256, StringComparer.Ordinal);
        hash.Add(PayloadSha256, StringComparer.Ordinal);
        foreach (CompletedResetEventSliceSnapshot selectedSlice in selectedSlices)
        {
            hash.Add(selectedSlice);
        }

        foreach (byte value in canonicalPayload)
        {
            hash.Add(value);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetEventSnapshot? left, CompletedResetEventSnapshot? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetEventSnapshot? left, CompletedResetEventSnapshot? right)
    {
        return !(left == right);
    }

    private bool HasEqualAuthority(CompletedResetEventSnapshot other)
    {
        return string.Equals(ActionIdentitySha256, other.ActionIdentitySha256, StringComparison.Ordinal)
            && string.Equals(InitializationIdentitySha256, other.InitializationIdentitySha256, StringComparison.Ordinal)
            && string.Equals(PolicyIdentitySha256, other.PolicyIdentitySha256, StringComparison.Ordinal)
            && string.Equals(ParameterSeed, other.ParameterSeed, StringComparison.Ordinal)
            && string.Equals(OptimizerVariantId, other.OptimizerVariantId, StringComparison.Ordinal);
    }

    private bool HasEqualGenerationState(CompletedResetEventSnapshot other)
    {
        return string.Equals(PreParameterGenerationId, other.PreParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(PostParameterGenerationId, other.PostParameterGenerationId, StringComparison.Ordinal)
            && string.Equals(PreLedgerSha256, other.PreLedgerSha256, StringComparison.Ordinal)
            && string.Equals(PostLedgerSha256, other.PostLedgerSha256, StringComparison.Ordinal)
            && string.Equals(PayloadSha256, other.PayloadSha256, StringComparison.Ordinal);
    }
}

/// <summary>Shared non-null element capture for immutable completed-reset snapshot collections.</summary>
internal static class CompletedResetSnapshotValidation
{
    internal static TItem[] Capture<TItem>(IReadOnlyList<TItem> source, string missingMessage)
        where TItem : class
    {
        TItem[] captured = new TItem[source.Count];
        for (int index = 0; index < captured.Length; index++)
        {
            captured[index] = source[index] ?? throw new ArgumentException(missingMessage, nameof(source));
        }

        return captured;
    }
}
