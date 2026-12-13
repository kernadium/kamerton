using System;
using System.Buffers;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.Contracts.V1.OptimizerArtifacts;

/// <summary>One structurally decoded entry from the closed ledger wire grammar.</summary>
internal readonly record struct NeuronResetGenerationLedgerWireEntry(
    int BlockNumber,
    int IntermediateIndex,
    int NeuronResetGeneration
);

/// <summary>Owns one strict JSON document while its ledger fields are decoded in order.</summary>
internal sealed class NeuronResetGenerationLedgerWireDocumentReader : IDisposable
{
    private static readonly string[] EntryFields = ["block_number", "intermediate_index", "neuron_reset_generation"];
    private static readonly string[] LedgerFields =
    [
        "initialization_event_identity_sha256",
        "neuron_reset_generation_entries",
        "schema",
    ];

    private readonly JsonDocument document;
    private readonly JsonElement entries;

    private NeuronResetGenerationLedgerWireDocumentReader(JsonDocument document)
    {
        this.document = document;
        JsonElement root = document.RootElement;
        RequireFields(root, LedgerFields, "neuron reset ledger");
        if (
            !string.Equals(
                RequireString(root, "schema"),
                NeuronResetGenerationLedgerWireGrammar.Schema,
                StringComparison.Ordinal
            )
        )
        {
            throw new OptimizerException("Neuron reset ledger schema is unsupported.");
        }

        entries = root.GetProperty("neuron_reset_generation_entries");
    }

    internal int EntryCount =>
        entries.ValueKind == JsonValueKind.Array
            ? entries.GetArrayLength()
            : throw new OptimizerException("neuron_reset_generation_entries must be a JSON array.");

    internal static NeuronResetGenerationLedgerWireDocumentReader Open(ReadOnlySpan<byte> payload)
    {
        NeuronResetGenerationLedgerWireCodec.RequireTinyAdapterExtent(payload.Length);
        try
        {
            _ = ProtocolJson.Canonicalize(payload);
            JsonDocument document = JsonDocument.Parse(payload.ToArray());
            try
            {
                return new NeuronResetGenerationLedgerWireDocumentReader(document);
            }
            catch
            {
                document.Dispose();
                throw;
            }
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Neuron reset ledger must be strict UTF-8 JSON.", error);
        }
    }

    internal string ReadInitializationEventIdentitySha256()
    {
        return RequireString(document.RootElement, "initialization_event_identity_sha256");
    }

    internal NeuronResetGenerationLedgerWireEntry ReadEntry(int entryIndex)
    {
        try
        {
            JsonElement entry = entries[entryIndex];
            RequireFields(entry, EntryFields, "neuron_reset_generation entry");
            return new NeuronResetGenerationLedgerWireEntry(
                ParseCanonicalDecimal(entry, "block_number"),
                ParseCanonicalDecimal(entry, "intermediate_index"),
                ParseGeneration(entry)
            );
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Neuron reset ledger must be strict UTF-8 JSON.", error);
        }
    }

    public void Dispose()
    {
        document.Dispose();
    }

    private static int ParseCanonicalDecimal(JsonElement owner, string propertyName)
    {
        JsonElement value = owner.GetProperty(propertyName);
        string? text = value.ValueKind == JsonValueKind.String ? value.GetString() : null;
        int parsed = 0;
        bool valid =
            !string.IsNullOrEmpty(text)
            && (text.Length == 1 || text[0] != '0')
            && ContainsOnlyAsciiDigits(text)
            && int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out parsed);
        return valid
            ? parsed
            : throw new OptimizerException($"{propertyName} must be a canonical unsigned-decimal string.");
    }

    private static int ParseGeneration(JsonElement owner)
    {
        JsonElement value = owner.GetProperty("neuron_reset_generation");
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out int generation)
            ? generation
            : throw new OptimizerException("neuron_reset_generation must be an integer in [1,30023997].");
    }

    private static string RequireString(JsonElement owner, string propertyName)
    {
        JsonElement value = owner.GetProperty(propertyName);
        return value.ValueKind == JsonValueKind.String
            ? value.GetString() ?? string.Empty
            : throw new OptimizerException($"Neuron reset ledger {propertyName} must be a JSON string.");
    }

    private static void RequireFields(JsonElement value, ReadOnlySpan<string> expectedFields, string role)
    {
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw new OptimizerException($"Each {role} must be one JSON object.");
        }

        int observedCount = 0;
        foreach (JsonProperty property in value.EnumerateObject())
        {
            observedCount++;
            if (!Contains(expectedFields, property.Name))
            {
                throw new OptimizerException($"{role} fields are incomplete or unknown.");
            }
        }

        if (observedCount != expectedFields.Length)
        {
            throw new OptimizerException($"{role} fields are incomplete or unknown.");
        }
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

    private static bool ContainsOnlyAsciiDigits(string value)
    {
        foreach (char character in value)
        {
            if (character is not (>= '0' and <= '9'))
            {
                return false;
            }
        }

        return true;
    }
}

/// <summary>Encodes and authenticates the closed canonical ledger wire grammar.</summary>
internal static class NeuronResetGenerationLedgerWireCodec
{
    // Implementation bound: whole-byte entry points accept payloads up to 16 MiB.
    internal const int TinyAdapterMaximumByteCount = 16 * 1024 * 1024;

    internal static byte[] Encode(
        string initializationEventIdentitySha256,
        ReadOnlySpan<NeuronResetGenerationLedgerWireEntry> entries
    )
    {
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("initialization_event_identity_sha256", initializationEventIdentitySha256);
            writer.WritePropertyName("neuron_reset_generation_entries");
            writer.WriteStartArray();
            foreach (NeuronResetGenerationLedgerWireEntry entry in entries)
            {
                WriteEntry(writer, entry);
            }

            writer.WriteEndArray();
            writer.WriteString("schema", NeuronResetGenerationLedgerWireGrammar.Schema);
            writer.WriteEndObject();
        }

        try
        {
            return ProtocolJson.Canonicalize(buffer.WrittenSpan);
        }
        catch (JsonException error)
        {
            throw new OptimizerException("Neuron reset ledger cannot be represented as RFC 8785 JSON.", error);
        }
    }

    internal static string Hash(ReadOnlySpan<byte> payload)
    {
        RequireTinyAdapterExtent(payload.Length);
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    internal static void RequireTinyAdapterExtent(int byteCount)
    {
        if (byteCount > TinyAdapterMaximumByteCount)
        {
            throw new OptimizerException(
                "Neuron reset ledger whole-byte adapter is limited to small artifacts; use streaming."
            );
        }
    }

    private static void WriteEntry(Utf8JsonWriter writer, NeuronResetGenerationLedgerWireEntry entry)
    {
        writer.WriteStartObject();
        writer.WriteString("block_number", entry.BlockNumber.ToString(CultureInfo.InvariantCulture));
        writer.WriteString("intermediate_index", entry.IntermediateIndex.ToString(CultureInfo.InvariantCulture));
        writer.WriteNumber("neuron_reset_generation", entry.NeuronResetGeneration);
        writer.WriteEndObject();
    }
}
