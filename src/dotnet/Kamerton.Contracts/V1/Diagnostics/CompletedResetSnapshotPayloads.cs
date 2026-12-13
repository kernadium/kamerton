using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Exact binary32 bit image plus SHA-256 of its TENSORPACK-001 payload bytes.</summary>
internal sealed class CompletedResetBinary32Payload : IEquatable<CompletedResetBinary32Payload>
{
    private readonly ReadOnlyCollection<int> bits;

    internal CompletedResetBinary32Payload(ReadOnlySpan<int> bits, string sha256)
    {
        this.bits = Array.AsReadOnly(bits.ToArray());
        Sha256 = sha256 ?? throw new ArgumentNullException(nameof(sha256));
    }

    internal IReadOnlyList<int> Bits => bits;

    internal string Sha256 { get; }

    public bool Equals(CompletedResetBinary32Payload? other)
    {
        return other is not null
            && string.Equals(Sha256, other.Sha256, StringComparison.Ordinal)
            && bits.SequenceEqual(other.bits);
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetBinary32Payload other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(Sha256, StringComparer.Ordinal);
        foreach (int bit in bits)
        {
            hash.Add(bit);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetBinary32Payload? left, CompletedResetBinary32Payload? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetBinary32Payload? left, CompletedResetBinary32Payload? right)
    {
        return !(left == right);
    }
}

/// <summary>Exact unsigned-byte image plus SHA-256 of its TENSORPACK-001 payload bytes.</summary>
internal sealed class CompletedResetBytePayload : IEquatable<CompletedResetBytePayload>
{
    private readonly ReadOnlyCollection<byte> bytes;

    internal CompletedResetBytePayload(ReadOnlySpan<byte> bytes, string sha256)
    {
        this.bytes = Array.AsReadOnly(bytes.ToArray());
        Sha256 = sha256 ?? throw new ArgumentNullException(nameof(sha256));
    }

    internal IReadOnlyList<byte> Bytes => bytes;

    internal string Sha256 { get; }

    public bool Equals(CompletedResetBytePayload? other)
    {
        return other is not null
            && string.Equals(Sha256, other.Sha256, StringComparison.Ordinal)
            && bytes.SequenceEqual(other.bytes);
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetBytePayload other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(Sha256, StringComparer.Ordinal);
        foreach (byte value in bytes)
        {
            hash.Add(value);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetBytePayload? left, CompletedResetBytePayload? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetBytePayload? left, CompletedResetBytePayload? right)
    {
        return !(left == right);
    }
}

/// <summary>Closed raw optimizer-moment schema; validation owns representation admission.</summary>
internal sealed record CompletedResetMomentSnapshot(
    string RepresentationId,
    CompletedResetBinary32Payload? Binary32,
    CompletedResetBytePayload? Codes,
    CompletedResetBinary32Payload? Scales
);

/// <summary>One parameter and its two raw optimizer-state members in graph order.</summary>
internal sealed class CompletedResetParameterSnapshot : IEquatable<CompletedResetParameterSnapshot>
{
    private readonly ReadOnlyCollection<ulong> dimensions;
    private readonly CompletedResetMomentSnapshot? firstMoment;
    private readonly CompletedResetMomentSnapshot? secondMoment;

    internal CompletedResetParameterSnapshot(
        string canonicalName,
        ReadOnlySpan<ulong> dimensions,
        CompletedResetBinary32Payload parameter,
        CompletedResetMomentSnapshot muonMomentum
    )
    {
        CanonicalName = canonicalName ?? throw new ArgumentNullException(nameof(canonicalName));
        this.dimensions = Array.AsReadOnly(dimensions.ToArray());
        Parameter = parameter ?? throw new ArgumentNullException(nameof(parameter));
        MuonMomentum = muonMomentum ?? throw new ArgumentNullException(nameof(muonMomentum));
    }

    internal CompletedResetParameterSnapshot(
        string canonicalName,
        ReadOnlySpan<ulong> dimensions,
        CompletedResetBinary32Payload parameter,
        CompletedResetMomentSnapshot firstMoment,
        CompletedResetMomentSnapshot secondMoment
    )
    {
        CanonicalName = canonicalName ?? throw new ArgumentNullException(nameof(canonicalName));
        this.dimensions = Array.AsReadOnly(dimensions.ToArray());
        Parameter = parameter ?? throw new ArgumentNullException(nameof(parameter));
        this.firstMoment = firstMoment ?? throw new ArgumentNullException(nameof(firstMoment));
        this.secondMoment = secondMoment ?? throw new ArgumentNullException(nameof(secondMoment));
    }

    internal string CanonicalName { get; }

    internal IReadOnlyList<ulong> Dimensions => dimensions;

    internal CompletedResetMomentSnapshot FirstMoment =>
        firstMoment ?? throw new InvalidOperationException("Muon momentum is not an AdamW first moment.");

    internal CompletedResetMomentSnapshot? MuonMomentum { get; }

    internal CompletedResetBinary32Payload Parameter { get; }

    internal CompletedResetMomentSnapshot SecondMoment =>
        secondMoment ?? throw new InvalidOperationException("Muon momentum has no second moment.");

    public bool Equals(CompletedResetParameterSnapshot? other)
    {
        return other is not null
            && string.Equals(CanonicalName, other.CanonicalName, StringComparison.Ordinal)
            && dimensions.SequenceEqual(other.dimensions)
            && Parameter.Equals(other.Parameter)
            && firstMoment == other.firstMoment
            && secondMoment == other.secondMoment
            && MuonMomentum == other.MuonMomentum;
    }

    public override bool Equals(object? value)
    {
        return value is CompletedResetParameterSnapshot other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(CanonicalName, StringComparer.Ordinal);
        foreach (ulong dimension in dimensions)
        {
            hash.Add(dimension);
        }

        hash.Add(Parameter);
        hash.Add(firstMoment);
        hash.Add(secondMoment);
        hash.Add(MuonMomentum);
        return hash.ToHashCode();
    }

    public static bool operator ==(CompletedResetParameterSnapshot? left, CompletedResetParameterSnapshot? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(CompletedResetParameterSnapshot? left, CompletedResetParameterSnapshot? right)
    {
        return !(left == right);
    }
}

/// <summary>Exact OPT-AGE-001 cohort products and update receipt.</summary>
internal sealed record CompletedResetCohortSnapshot(
    CompletedResetBinary32Payload FirstBetaProduct,
    CompletedResetBinary32Payload SecondBetaProduct,
    ulong UpdateCount
);
