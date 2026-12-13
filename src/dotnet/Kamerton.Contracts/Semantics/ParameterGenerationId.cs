using System;

namespace Kamerton.Contracts.Semantics;

/// <summary>Strong lowercase SHA-256 identity of one complete ordered parameter generation.</summary>
public sealed record class ParameterGenerationId
{
    private const int Sha256ByteCount = 32;
    private const int Sha256CharacterCount = Sha256ByteCount * 2;

    private ParameterGenerationId(string value)
    {
        Value = value;
    }

    /// <summary>Gets the canonical lowercase SHA-256 text.</summary>
    public string Value { get; }

    /// <summary>Creates an identity from exactly one SHA-256 digest.</summary>
    public static ParameterGenerationId FromSha256(ReadOnlySpan<byte> digest)
    {
        return digest.Length == Sha256ByteCount
            ? new ParameterGenerationId(Convert.ToHexString(digest).ToLowerInvariant())
            : throw new ArgumentException("Parameter generation digest must contain exactly 32 bytes.", nameof(digest));
    }

    /// <summary>Parses exactly 64 lowercase hexadecimal SHA-256 characters.</summary>
    public static ParameterGenerationId Parse(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        if (value.Length != Sha256CharacterCount || !Kamerton.Contracts.V1.HexDigestFormat.IsLowerHex(value))
        {
            throw InvalidIdentity(nameof(value));
        }

        return new ParameterGenerationId(value);
    }

    /// <inheritdoc />
    public override string ToString()
    {
        return Value;
    }

    private static ArgumentException InvalidIdentity(string parameterName)
    {
        return new ArgumentException(
            "Parameter generation identity must contain 64 lowercase hexadecimal characters.",
            parameterName
        );
    }
}
