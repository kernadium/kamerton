using System;
using System.Diagnostics.CodeAnalysis;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1;

/// <summary>Authenticates one named input or committed output artifact.</summary>
/// <param name="Name">Canonical artifact role name.</param>
/// <param name="ContractId">Versioned artifact contract identity.</param>
/// <param name="MediaType">Declared artifact media type.</param>
/// <param name="Path">Request-relative artifact path.</param>
/// <param name="ByteCount">Exact artifact length in bytes.</param>
/// <param name="Sha256">Lowercase SHA-256 identity of the exact bytes.</param>
public sealed record ArtifactReference(
    [property: JsonPropertyName("name"), JsonPropertyOrder(0)] string Name,
    [property: JsonPropertyName("contract_id"), JsonPropertyOrder(1)] string ContractId,
    [property: JsonPropertyName("media_type"), JsonPropertyOrder(2)] string MediaType,
    [property: JsonPropertyName("path"), JsonPropertyOrder(3)] string Path,
    [property: JsonPropertyName("byte_count"), JsonPropertyOrder(4)] string ByteCount,
    [property: JsonPropertyName("sha256"), JsonPropertyOrder(5)] string Sha256
);

/// <summary>Checks only the lexical SHA-256 wire form, never a digest's associated bytes.</summary>
internal static class HexDigestFormat
{
    internal static bool IsLowerSha256([NotNullWhen(true)] string? value)
    {
        // PROTOCOL-001 renders a 32-byte SHA-256 as exactly 64 lowercase ASCII hexadecimal characters.
        return value is { Length: 64 } && IsLowerHex(value);
    }

    /// <summary>Returns whether every character is a lowercase ASCII hexadecimal digit.</summary>
    internal static bool IsLowerHex(ReadOnlySpan<char> value)
    {
        foreach (char character in value)
        {
            if (character is not (>= '0' and <= '9') and not (>= 'a' and <= 'f'))
            {
                return false;
            }
        }

        return true;
    }
}
