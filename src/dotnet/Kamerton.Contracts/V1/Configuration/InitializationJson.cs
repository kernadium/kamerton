using System;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Closed JSON and scalar admission shared by ordinary initialization records and their input.</summary>
internal static class InitializationJson
{
    internal static JsonDocument Authenticate(ReadOnlySpan<byte> payload, int expectedByteCount, string expectedSha256)
    {
        RequireSha256(expectedSha256);
        if (
            expectedByteCount != payload.Length
            || !CryptographicOperations.FixedTimeEquals(SHA256.HashData(payload), Convert.FromHexString(expectedSha256))
        )
        {
            throw new ArgumentException(
                "Initialization payload byte count or SHA-256 does not match its containing identity."
            );
        }

        try
        {
            byte[] canonical = ProtocolJson.Canonicalize(payload);
            return payload.SequenceEqual(canonical)
                ? JsonDocument.Parse(canonical)
                : throw new ArgumentException(
                    "Initialization payload must use exact canonical RFC 8785 bytes without a trailing newline."
                );
        }
        catch (JsonException error)
        {
            throw new ArgumentException("Initialization payload is not strict canonical JSON.", error);
        }
    }

    internal static void RequireFields(JsonElement value, ReadOnlySpan<string> names)
    {
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw new ArgumentException("Initialization record must be an object.");
        }

        int count = 0;
        foreach (JsonProperty property in value.EnumerateObject())
        {
            if (!names.Contains(property.Name))
            {
                throw new ArgumentException($"Initialization record contains unknown member {property.Name}.");
            }

            count++;
        }

        if (count != names.Length)
        {
            throw new ArgumentException("Initialization record is missing a required member.");
        }
    }

    internal static string ReadString(JsonElement value)
    {
        return value.ValueKind == JsonValueKind.String && value.GetString() is string text
            ? text
            : throw new ArgumentException("Initialization member must be a string.");
    }

    internal static ulong ReadSeed(JsonElement value)
    {
        string seed = ReadString(value);
        return
            seed.Length == 18
            && seed.StartsWith("0x", StringComparison.Ordinal)
            && HexDigestFormat.IsLowerHex(seed.AsSpan(2))
            && ulong.TryParse(
                seed.AsSpan(2),
                NumberStyles.AllowHexSpecifier,
                CultureInfo.InvariantCulture,
                out ulong parsed
            )
            ? parsed
            : throw new ArgumentException(
                "parameter_seed must be 0x plus exactly sixteen lowercase hexadecimal digits."
            );
    }

    internal static string RequireSha256(string? value)
    {
        return HexDigestFormat.IsLowerSha256(value)
            ? value
            : throw new ArgumentException(
                "Initialization SHA-256 must contain exactly 64 lowercase hexadecimal digits."
            );
    }
}
