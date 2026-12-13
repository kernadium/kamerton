using System;
using System.Collections.Generic;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using Kamerton.Contracts.V1.CanonicalJson;

namespace Kamerton.Contracts.V1;

/// <summary>Strict JSON parsing, serialization, and RFC 8785 request identity helpers.</summary>
public static class ProtocolJson
{
    // PROTOCOL-001 implementation resource budget: nested JSON is limited to 64 containers;
    // changing this value changes this projection's admitted request set.
    private const int MaximumJsonDepth = 64;
    private static readonly JsonSerializerOptions SerializerOptions = CreateOptions();

    /// <summary>Parses one closed request after rejecting BOMs and duplicate members.</summary>
    /// <param name="utf8Json">Exact UTF-8 request bytes.</param>
    /// <returns>The strongly typed request.</returns>
    public static EngineRequest DeserializeRequest(ReadOnlySpan<byte> utf8Json)
    {
        RejectByteOrderMark(utf8Json);
        RejectDuplicateProperties(utf8Json);
        try
        {
            return JsonSerializer.Deserialize<EngineRequest>(utf8Json, SerializerOptions)
                ?? throw new JsonException("Engine request must be a JSON object.");
        }
        catch (JsonException error)
        {
            throw new ArgumentException("Engine request schema is invalid.", error);
        }
    }

    /// <summary>Returns the RFC 8785 canonical form of one JSON value.</summary>
    /// <param name="utf8Json">Exact UTF-8 JSON bytes.</param>
    /// <returns>Canonical UTF-8 JSON without trailing whitespace.</returns>
    public static byte[] Canonicalize(ReadOnlySpan<byte> utf8Json)
    {
        RejectByteOrderMark(utf8Json);
        RejectDuplicateProperties(utf8Json);
        return Rfc8785Json.Canonicalize(utf8Json);
    }

    /// <summary>
    /// Preserves ordinary structural JSON admission while explicitly selecting finite artifact-number domain.
    /// </summary>
    internal static byte[] CanonicalizeNumericalArtifact(ReadOnlySpan<byte> utf8Json)
    {
        RejectByteOrderMark(utf8Json);
        RejectDuplicateProperties(utf8Json);
        return Rfc8785Json.CanonicalizeNumericalArtifact(utf8Json);
    }

    /// <summary>
    /// Serializes typed numerical evidence without losing original binary64 bits before canonicalization.
    /// </summary>
    internal static byte[] SerializeNumericalArtifact<TValue>(TValue value)
    {
        return CanonicalizeNumericalArtifact(JsonSerializer.SerializeToUtf8Bytes(value, SerializerOptions));
    }

    /// <summary>Snapshots an existing typed report value using the same number writer as its final envelope.</summary>
    internal static JsonElement SerializeReportValue<TValue>(TValue value)
    {
        return JsonSerializer.SerializeToElement(value, SerializerOptions);
    }

    /// <summary>Returns the lowercase SHA-256 of one RFC 8785 canonical JSON value.</summary>
    /// <param name="utf8Json">Exact UTF-8 JSON bytes.</param>
    /// <returns>Lowercase hexadecimal SHA-256 identity.</returns>
    public static string CanonicalSha256(ReadOnlySpan<byte> utf8Json)
    {
        byte[] canonical = Canonicalize(utf8Json);
        return Convert.ToHexStringLower(SHA256.HashData(canonical));
    }

    /// <summary>Serializes one closed report envelope to UTF-8 JSON.</summary>
    /// <param name="report">Validated protocol report.</param>
    /// <returns>Exact serialized report bytes.</returns>
    public static byte[] SerializeReport(EngineReport report)
    {
        ArgumentNullException.ThrowIfNull(report);
        byte[] serialized = JsonSerializer.SerializeToUtf8Bytes(report, SerializerOptions);
        return CanonicalizeNumericalArtifact(serialized);
    }

    private static JsonSerializerOptions CreateOptions()
    {
        JsonSerializerOptions options = new()
        {
            AllowTrailingCommas = false,
            MaxDepth = MaximumJsonDepth,
            PropertyNameCaseInsensitive = false,
            ReadCommentHandling = JsonCommentHandling.Disallow,
            RespectNullableAnnotations = true,
            RespectRequiredConstructorParameters = true,
            TypeInfoResolver = new DefaultJsonTypeInfoResolver(),
            UnmappedMemberHandling = JsonUnmappedMemberHandling.Disallow,
            WriteIndented = false,
        };
        options.Converters.Add(new CanonicalBinary64JsonConverter());
        options.MakeReadOnly();
        return options;
    }

    private static void RejectByteOrderMark(ReadOnlySpan<byte> utf8Json)
    {
        if (utf8Json.Length >= 3 && utf8Json[0] == 0xEF && utf8Json[1] == 0xBB && utf8Json[2] == 0xBF)
        {
            throw new JsonException("Protocol JSON must not contain a UTF-8 byte-order mark.");
        }
    }

    private static void RejectDuplicateProperties(ReadOnlySpan<byte> utf8Json)
    {
        Utf8JsonReader reader = new(
            utf8Json,
            new JsonReaderOptions
            {
                AllowTrailingCommas = false,
                CommentHandling = JsonCommentHandling.Disallow,
                MaxDepth = MaximumJsonDepth,
            }
        );
        List<HashSet<string>?> containers = [];
        while (reader.Read())
        {
            UpdateContainers(ref reader, containers);
        }
    }

    private static void UpdateContainers(ref Utf8JsonReader reader, List<HashSet<string>?> containers)
    {
        switch (reader.TokenType)
        {
            case JsonTokenType.StartObject:
                containers.Add([with(StringComparer.Ordinal)]);
                break;
            case JsonTokenType.StartArray:
                containers.Add(null);
                break;
            case JsonTokenType.EndObject:
            case JsonTokenType.EndArray:
                containers.RemoveAt(containers.Count - 1);
                break;
            case JsonTokenType.PropertyName:
                AddProperty(reader.GetString(), containers);
                break;
        }
    }

    private static void AddProperty(string? propertyName, List<HashSet<string>?> containers)
    {
        HashSet<string>? properties = containers.Count == 0 ? null : containers[^1];
        if (propertyName is null || properties is null || !properties.Add(propertyName))
        {
            throw new JsonException($"Duplicate or misplaced JSON property: {propertyName}.");
        }
    }
}

/// <summary>Frozen protocol identities, status values, and process exit codes.</summary>
public static class ProtocolConstants
{
    /// <summary>Reason for the recognized FP16 dtype outside the current training recipe.</summary>
    public const string Fp16NotInTrainingRecipeReasonCode = "fp16_not_in_training_recipe";

    /// <summary>Reason for a valid request that reached an unfinished operation route.</summary>
    public const string OperationNotImplementedReasonCode = "operation_not_implemented";

    /// <summary>Versioned engine-protocol contract identity.</summary>
    public const string ContractId = "kamerton:engine_protocol:1.0";

    /// <summary>Successful-operation status.</summary>
    public const string SuccessStatus = "success";

    /// <summary>Reached operation failed after admitting a valid request.</summary>
    public const string FailedStatus = "failed";

    /// <summary>Invalid request or unsupported configuration status.</summary>
    public const string UsageOrConfigurationErrorStatus = "usage_or_configuration_error";

    /// <summary>Non-finite observation status.</summary>
    public const string NonFiniteStatus = "non_finite";

    /// <summary>Input, format, checksum, or output-commit failure status.</summary>
    public const string IoOrFormatErrorStatus = "io_or_format_error";

    /// <summary>Exact-capability refusal status.</summary>
    public const string CapabilityRefusedStatus = "capability_refused";

    /// <summary>Successful operation exit code.</summary>
    public const int SuccessExitCode = 0;

    /// <summary>Reached-operation failure exit code when a valid report is published.</summary>
    public const int FailedExitCode = 1;

    /// <summary>Invalid request or unsupported configuration exit code.</summary>
    public const int UsageOrConfigurationErrorExitCode = 2;

    /// <summary>Non-finite observation exit code.</summary>
    public const int NonFiniteExitCode = 3;

    /// <summary>Input, format, checksum, or output-commit failure exit code.</summary>
    public const int IoOrFormatErrorExitCode = 4;

    /// <summary>Exact-capability refusal exit code.</summary>
    public const int CapabilityRefusedExitCode = 5;
}
