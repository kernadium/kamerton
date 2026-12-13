using System;
using System.Text.Json;
using System.Text.Json.Serialization;

namespace Kamerton.Contracts.V1.CanonicalJson;

/// <summary>Preserves original typed binary64 bits before any JSON writer can shorten them incorrectly.</summary>
internal static class CanonicalJsonNumbers
{
    internal static void WriteNumber(Utf8JsonWriter writer, string propertyName, double value)
    {
        writer.WritePropertyName(propertyName);
        WriteValue(writer, value);
    }

    internal static void WriteValue(Utf8JsonWriter writer, double value)
    {
        writer.WriteRawValue(CanonicalBinary64.Format(value));
    }
}

internal sealed class CanonicalBinary64JsonConverter : JsonConverter<double>
{
    public override double Read(ref Utf8JsonReader reader, Type typeToConvert, JsonSerializerOptions options)
    {
        double value = reader.GetDouble();
        return double.IsFinite(value)
            ? value
            : throw new JsonException("Canonical JSON requires a finite binary64 value.");
    }

    public override void Write(Utf8JsonWriter writer, double value, JsonSerializerOptions options)
    {
        CanonicalJsonNumbers.WriteValue(writer, value);
    }
}
