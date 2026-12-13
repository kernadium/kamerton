using System;
using System.Buffers;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Configuration;

/// <summary>Exact RFC 8785 codec for ordinary initialization lineage.</summary>
public static class InitializationRecordCodec
{
    private static readonly string[] RecordFields =
    [
        "contract_id",
        "model_sha256",
        "parameter_seed",
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
        "initializer_algorithm_id",
        "parameter_tensorpack",
        "parameter_generation_id",
        "initial_state_tensorpack_or_null",
    ];

    private static readonly string[] ReferenceFields =
    [
        "name",
        "contract_id",
        "media_type",
        "path",
        "byte_count",
        "sha256",
    ];

    /// <summary>Encodes one exact immutable record as canonical JSON bytes.</summary>
    public static byte[] Encode(InitializationRecord value)
    {
        ArgumentNullException.ThrowIfNull(value);
        InitializationRecord snapshot = Snapshot(value);
        ArrayBufferWriter<byte> buffer = new();
        using (Utf8JsonWriter writer = new(buffer))
        {
            writer.WriteStartObject();
            writer.WriteString("contract_id", InitializationRecord.ContractId);
            writer.WriteString("model_sha256", snapshot.ModelSha256);
            writer.WriteString("parameter_seed", snapshot.ParameterSeed);
            snapshot.Versions.WriteTo(writer);
            writer.WriteString("initializer_algorithm_id", snapshot.InitializerAlgorithm);
            WriteReference(writer, "parameter_tensorpack", snapshot.ParameterTensorPack);
            writer.WriteString("parameter_generation_id", snapshot.ParameterGenerationId);
            if (snapshot.InitialStateTensorPackOrNull is ArtifactReference state)
            {
                WriteReference(writer, "initial_state_tensorpack_or_null", state);
            }
            else
            {
                writer.WriteNull("initial_state_tensorpack_or_null");
            }

            writer.WriteEndObject();
        }

        return ProtocolJson.Canonicalize(buffer.WrittenSpan);
    }

    /// <summary>Authenticates and decodes only the exact current ordinary record.</summary>
    public static InitializationRecord Parse(ReadOnlySpan<byte> payload, int expectedByteCount, string expectedSha256)
    {
        try
        {
            using JsonDocument document = InitializationJson.Authenticate(payload, expectedByteCount, expectedSha256);
            JsonElement root = document.RootElement;
            InitializationJson.RequireFields(root, RecordFields);
            RequireValue(root.GetProperty("contract_id"), InitializationRecord.ContractId);
            JsonElement state = root.GetProperty("initial_state_tensorpack_or_null");
            InitializationRecord record = new(
                InitializationJson.ReadString(root.GetProperty("model_sha256")),
                InitializationJson.ReadString(root.GetProperty("parameter_seed")),
                ConsumedVersions.FromRecord(root),
                ReadReference(root.GetProperty("parameter_tensorpack")),
                InitializationJson.ReadString(root.GetProperty("parameter_generation_id")),
                state.ValueKind == JsonValueKind.Null ? null : ReadReference(state)
            );
            return Encode(record).AsSpan().SequenceEqual(payload)
                ? record
                : throw new InitializationRecordException(
                    "Initialization record bytes disagree with their typed values."
                );
        }
        catch (InitializationRecordException)
        {
            throw;
        }
        catch (Exception error) when (error is ArgumentException or JsonException or FormatException)
        {
            throw new InitializationRecordException("Initialization record is invalid.", error);
        }
    }

    /// <summary>Returns the lowercase SHA-256 of exact encoded record bytes.</summary>
    public static string ComputeSha256(ReadOnlySpan<byte> payload)
    {
        return Convert.ToHexStringLower(SHA256.HashData(payload));
    }

    private static InitializationRecord Snapshot(InitializationRecord value)
    {
        return new InitializationRecord(
            value.ModelSha256,
            value.ParameterSeed,
            value.Versions,
            value.ParameterTensorPack,
            value.ParameterGenerationId,
            value.InitialStateTensorPackOrNull
        );
    }

    private static ArtifactReference ReadReference(JsonElement value)
    {
        InitializationJson.RequireFields(value, ReferenceFields);
        return new ArtifactReference(
            InitializationJson.ReadString(value.GetProperty("name")),
            InitializationJson.ReadString(value.GetProperty("contract_id")),
            InitializationJson.ReadString(value.GetProperty("media_type")),
            InitializationJson.ReadString(value.GetProperty("path")),
            InitializationJson.ReadString(value.GetProperty("byte_count")),
            InitializationJson.ReadString(value.GetProperty("sha256"))
        );
    }

    private static void WriteReference(Utf8JsonWriter writer, string propertyName, ArtifactReference value)
    {
        writer.WriteStartObject(propertyName);
        writer.WriteString("name", value.Name);
        writer.WriteString("contract_id", value.ContractId);
        writer.WriteString("media_type", value.MediaType);
        writer.WriteString("path", value.Path);
        writer.WriteString("byte_count", value.ByteCount);
        writer.WriteString("sha256", value.Sha256);
        writer.WriteEndObject();
    }

    private static void RequireValue(JsonElement value, string expected)
    {
        if (!string.Equals(InitializationJson.ReadString(value), expected, StringComparison.Ordinal))
        {
            throw new InitializationRecordException("Initialization contract identity is unsupported.");
        }
    }
}

internal static class InitializationRecordValidation
{
    internal static void RequireByteCount(string? value)
    {
        if (
            value is null
            || value.Length == 0
            || value[0] == '0'
            || !ulong.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out ulong parsed)
            || parsed == 0
            || !string.Equals(parsed.ToString(CultureInfo.InvariantCulture), value, StringComparison.Ordinal)
        )
        {
            throw new InitializationRecordException(
                "Artifact byte_count must be a positive canonical unsigned decimal."
            );
        }
    }

    internal static void RequirePath(string? value)
    {
        if (string.IsNullOrEmpty(value) || value[0] == '/' || value.Contains('\0', StringComparison.Ordinal))
        {
            throw new InitializationRecordException("Artifact path must be canonical, relative, and traversal-free.");
        }

        foreach (string component in value.Split('/'))
        {
            if (component.Length == 0 || component is "." or "..")
            {
                throw new InitializationRecordException(
                    "Artifact path must be canonical, relative, and traversal-free."
                );
            }
        }
    }
}
