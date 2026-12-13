using System;
using System.Globalization;
using System.IO;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Kamerton.Educational.DataType;

internal static class ScalarConversionKatJson
{
    internal static ulong ParseFiniteBinary64(JsonElement owner, string propertyName)
    {
        ulong bits = ParseHex64(owner, propertyName);
        return ((bits >> 52) & 0x7FF) != 0x7FF
            ? bits
            : throw new InvalidDataException("Conversion KAT sources must be finite binary64 values.");
    }

    internal static uint ParseHex32(JsonElement owner, string propertyName)
    {
        string value = RequiredString(owner, propertyName);
        RequireLowerHex(value, 8, propertyName);
        return uint.Parse(value, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }

    internal static ushort ParseHex16(JsonElement owner, string propertyName)
    {
        string value = RequiredString(owner, propertyName);
        RequireLowerHex(value, 4, propertyName);
        return ushort.Parse(value, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }

    internal static void RequireLowerHex(string value, int length, string label)
    {
        if (value.Length != length)
        {
            throw new InvalidDataException($"Conversion KAT {label} has a noncanonical width.");
        }

        if (!Kamerton.Contracts.V1.HexDigestFormat.IsLowerHex(value))
        {
            throw new InvalidDataException($"Conversion KAT {label} must be lowercase hexadecimal.");
        }
    }

    internal static string PayloadSha256(JsonElement value)
    {
        byte[] payload = Encoding.UTF8.GetBytes(value.GetRawText());
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    internal static void RequireArrayCount(JsonElement value, int expectedCount, string label)
    {
        if (value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != expectedCount)
        {
            throw new InvalidDataException($"Conversion KAT {label} does not have its retained denominator.");
        }
    }

    internal static void RequireFields(JsonElement value, ReadOnlySpan<string> expectedFields, string label)
    {
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw new InvalidDataException($"Conversion KAT {label} must be an object.");
        }

        int observedCount = 0;
        foreach (JsonProperty property in value.EnumerateObject())
        {
            observedCount++;
            if (!Contains(expectedFields, property.Name))
            {
                throw new InvalidDataException($"Conversion KAT {label} has an unknown field.");
            }
        }

        if (observedCount != expectedFields.Length)
        {
            throw new InvalidDataException($"Conversion KAT {label} is missing a required field.");
        }
    }

    internal static string RequiredString(JsonElement owner, string propertyName)
    {
        JsonElement value = owner.ValueKind == JsonValueKind.Object ? owner.GetProperty(propertyName) : owner;
        return value.ValueKind == JsonValueKind.String && !string.IsNullOrEmpty(value.GetString())
            ? value.GetString()!
            : throw new InvalidDataException($"Conversion KAT {propertyName} must be a nonempty string.");
    }

    internal static void RequireEqual(string actual, string expected, string label)
    {
        if (!string.Equals(actual, expected, StringComparison.Ordinal))
        {
            throw new InvalidDataException($"Conversion KAT {label} does not match its retained identity.");
        }
    }

    private static ulong ParseHex64(JsonElement owner, string propertyName)
    {
        string value = RequiredString(owner, propertyName);
        RequireLowerHex(value, 16, propertyName);
        return ulong.Parse(value, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture);
    }

    private static bool Contains(ReadOnlySpan<string> values, string candidate)
    {
        foreach (string value in values)
        {
            if (string.Equals(value, candidate, StringComparison.Ordinal))
            {
                return true;
            }
        }

        return false;
    }
}
