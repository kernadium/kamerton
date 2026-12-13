using System;
using System.Buffers;
using System.Collections.Generic;
using System.Globalization;
using System.Text;
using System.Text.Json;

namespace Kamerton.Contracts.V1.CanonicalJson;

internal static class Rfc8785Json
{
    // PROTOCOL-001 implementation resource budget mirrors the parser's 64-container limit;
    // changing this value changes this projection's admitted canonicalization set.
    private const int MaximumJsonDepth = 64;

    // PROTOCOL-001 request identity uses the interoperable binary64 integer domain ±(2^53 - 1);
    // changing this limit changes which request bytes the protocol projection accepts.
    private const long MaximumSafeInteger = 9_007_199_254_740_991;

    internal static byte[] Canonicalize(ReadOnlySpan<byte> utf8Json)
    {
        return Canonicalize(utf8Json, enforceRequestIntegerDomain: true);
    }

    /// <summary>
    /// Formats finite binary64 artifact numbers without treating their integral rendering as a protocol count.
    /// </summary>
    internal static byte[] CanonicalizeNumericalArtifact(ReadOnlySpan<byte> utf8Json)
    {
        return Canonicalize(utf8Json, enforceRequestIntegerDomain: false);
    }

    private static byte[] Canonicalize(ReadOnlySpan<byte> utf8Json, bool enforceRequestIntegerDomain)
    {
        using JsonDocument document = JsonDocument.Parse(
            utf8Json.ToArray(),
            new JsonDocumentOptions
            {
                AllowTrailingCommas = false,
                CommentHandling = JsonCommentHandling.Disallow,
                MaxDepth = MaximumJsonDepth,
            }
        );
        ArrayBufferWriter<byte> output = new();
        WriteElement(document.RootElement, output, enforceRequestIntegerDomain);
        return output.WrittenSpan.ToArray();
    }

    private static void WriteElement(
        JsonElement element,
        ArrayBufferWriter<byte> output,
        bool enforceRequestIntegerDomain
    )
    {
        switch (element.ValueKind)
        {
            case JsonValueKind.Object:
                WriteObject(element, output, enforceRequestIntegerDomain);
                break;
            case JsonValueKind.Array:
                WriteArray(element, output, enforceRequestIntegerDomain);
                break;
            case JsonValueKind.String:
                WriteString(element.GetString() ?? string.Empty, output);
                break;
            case JsonValueKind.Number:
                WriteAscii(CanonicalNumber(element.GetRawText(), enforceRequestIntegerDomain), output);
                break;
            case JsonValueKind.True:
                WriteAscii("true", output);
                break;
            case JsonValueKind.False:
                WriteAscii("false", output);
                break;
            case JsonValueKind.Null:
                WriteAscii("null", output);
                break;
            default:
                throw new JsonException("Value is outside the RFC 8785 JSON domain.");
        }
    }

    private static void WriteObject(
        JsonElement element,
        ArrayBufferWriter<byte> output,
        bool enforceRequestIntegerDomain
    )
    {
        List<JsonProperty> properties = [.. element.EnumerateObject()];
        properties.Sort(static (left, right) => string.CompareOrdinal(left.Name, right.Name));
        WriteByte((byte)'{', output);
        for (int index = 0; index < properties.Count; index++)
        {
            if (index != 0)
            {
                WriteByte((byte)',', output);
            }

            WriteString(properties[index].Name, output);
            WriteByte((byte)':', output);
            WriteElement(properties[index].Value, output, enforceRequestIntegerDomain);
        }

        WriteByte((byte)'}', output);
    }

    private static void WriteArray(
        JsonElement element,
        ArrayBufferWriter<byte> output,
        bool enforceRequestIntegerDomain
    )
    {
        WriteByte((byte)'[', output);
        int index = 0;
        foreach (JsonElement item in element.EnumerateArray())
        {
            if (index++ != 0)
            {
                WriteByte((byte)',', output);
            }

            WriteElement(item, output, enforceRequestIntegerDomain);
        }

        WriteByte((byte)']', output);
    }

    private static void WriteString(string value, ArrayBufferWriter<byte> output)
    {
        WriteByte((byte)'"', output);
        for (int index = 0; index < value.Length; index++)
        {
            char character = value[index];
            if (character is <= '\u001F' or '"' or '\\')
            {
                WriteEscapedCharacter(character, output);
                continue;
            }

            int characterCount = char.IsHighSurrogate(character) ? 2 : 1;
            if (
                (characterCount == 2 && (index + 1 >= value.Length || !char.IsLowSurrogate(value[index + 1])))
                || char.IsLowSurrogate(character)
            )
            {
                throw new JsonException("RFC 8785 strings must contain valid Unicode scalar values.");
            }

            WriteUtf8(value.AsSpan(index, characterCount), output);
            index += characterCount - 1;
        }

        WriteByte((byte)'"', output);
    }

    private static void WriteEscapedCharacter(char character, ArrayBufferWriter<byte> output)
    {
        string? shortEscape = character switch
        {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\b' => "\\b",
            '\f' => "\\f",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            _ => null,
        };
        if (shortEscape is not null)
        {
            WriteAscii(shortEscape, output);
            return;
        }

        WriteAscii($"\\u{(int)character:x4}", output);
    }

    private static string CanonicalNumber(string raw, bool enforceRequestIntegerDomain)
    {
        if (enforceRequestIntegerDomain)
        {
            RequireRequestInteger(raw);
        }
        return
            double.TryParse(raw, NumberStyles.Float, CultureInfo.InvariantCulture, out double value)
            && double.IsFinite(value)
            ? CanonicalBinary64.Format(value)
            : throw new JsonException("Number is outside the RFC 8785 binary64 domain.");
    }

    private static void RequireRequestInteger(string raw)
    {
        if (
            IsIntegerLexeme(raw)
            && (
                !long.TryParse(raw, NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture, out long integer)
                || integer < -MaximumSafeInteger
                || integer > MaximumSafeInteger
            )
        )
        {
            throw new JsonException("Integer is outside the RFC 8785 safe domain.");
        }
    }

    private static bool IsIntegerLexeme(string value)
    {
        return value.IndexOfAny(['.', 'e', 'E']) < 0;
    }

    private static void WriteAscii(string value, ArrayBufferWriter<byte> output)
    {
        int byteCount = Encoding.ASCII.GetByteCount(value);
        Span<byte> destination = output.GetSpan(byteCount);
        int written = Encoding.ASCII.GetBytes(value, destination);
        output.Advance(written);
    }

    private static void WriteUtf8(ReadOnlySpan<char> value, ArrayBufferWriter<byte> output)
    {
        int byteCount = Encoding.UTF8.GetByteCount(value);
        Span<byte> destination = output.GetSpan(byteCount);
        int written = Encoding.UTF8.GetBytes(value, destination);
        output.Advance(written);
    }

    private static void WriteByte(byte value, ArrayBufferWriter<byte> output)
    {
        output.GetSpan(1)[0] = value;
        output.Advance(1);
    }
}
