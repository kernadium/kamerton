using System;
using System.Globalization;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Resolves RFC 6901 JSON Pointer references within a parsed JSON element.</summary>
internal static class CapabilityJsonPointer
{
    internal static JsonElement Resolve(JsonElement root, string pointer)
    {
        ArgumentNullException.ThrowIfNull(pointer);
        if (pointer.Length == 0)
        {
            return root;
        }

        if (pointer[0] != '/')
        {
            throw new ArgumentException("JSON pointer must be empty or begin with '/'.", nameof(pointer));
        }

        JsonElement current = root;
        foreach (string encodedSegment in pointer[1..].Split('/'))
        {
            string segment = encodedSegment
                .Replace("~1", "/", StringComparison.Ordinal)
                .Replace("~0", "~", StringComparison.Ordinal);
            current =
                current.ValueKind == JsonValueKind.Array
                    ? current[int.Parse(segment, NumberStyles.None, CultureInfo.InvariantCulture)]
                    : current.GetProperty(segment);
        }

        return current;
    }
}
