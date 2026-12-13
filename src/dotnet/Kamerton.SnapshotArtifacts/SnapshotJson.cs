using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.SnapshotArtifacts;

/// <summary>Closed graph-snapshot JSON shape checks before identity comparisons.</summary>
internal static partial class SnapshotJson
{
    internal static void RequireReportShape(JsonElement report)
    {
        RequireFields(
            report,
            "contract_id",
            "request_id",
            "request_sha256",
            "verb",
            "status",
            "exit_code",
            "requested_execution",
            "resolved_execution",
            "inputs",
            "outputs",
            "refusal",
            "error",
            "capabilities",
            "provenance"
        );
        foreach (string name in new[] { "inputs", "outputs" })
        {
            JsonElement artifacts = report.GetProperty(name);
            RequireArray(artifacts);
            foreach (JsonElement artifact in artifacts.EnumerateArray())
            {
                RequireFields(artifact, "name", "contract_id", "media_type", "path", "byte_count", "sha256");
                foreach (JsonProperty property in artifact.EnumerateObject())
                {
                    if (property.Value.ValueKind != JsonValueKind.String)
                    {
                        throw new JsonException("Producer report artifact fields must be strings.");
                    }
                }

                RequireCount(artifact.GetProperty("byte_count"));
                RequireDigest(artifact.GetProperty("sha256"));
            }
        }
    }

    internal static void RequireSnapshotShape(JsonElement snapshot)
    {
        RequireFields(
            snapshot,
            "spec_versions",
            "file_format_versions",
            "protocol_versions",
            "configuration_sha256",
            "parameter_inventory_sha256",
            "parameter_generation_id",
            "parameter_fingerprint_sha256",
            "optimizer_state_identity",
            "prng_identity",
            "input_artifact_identities",
            "target_artifact_identity",
            "execution_identities",
            "producer_identity",
            "snapshot_identity",
            "payload_inventory_identity"
        );
        foreach (string category in new[] { "spec_versions", "file_format_versions", "protocol_versions" })
        {
            ConsumedVersions.RequireMap(snapshot.GetProperty(category));
        }
        foreach (JsonProperty property in snapshot.EnumerateObject())
        {
            if (
                property.Name.EndsWith("_sha256", StringComparison.Ordinal)
                || property.Name == "parameter_generation_id"
            )
            {
                RequireDigest(property.Value);
            }
        }

        RequireFields(
            snapshot.GetProperty("snapshot_identity"),
            "producer_verb",
            "phase",
            "type",
            "payload_artifact_name"
        );
        RequireFields(snapshot.GetProperty("execution_identities"), "requested_execution", "resolved_execution");
        JsonElement inputs = snapshot.GetProperty("input_artifact_identities");
        RequireArray(inputs);
        foreach (JsonElement input in inputs.EnumerateArray())
        {
            RequireContentIdentity(input);
        }

        JsonElement payload = snapshot.GetProperty("payload_inventory_identity");
        RequireFields(payload, "artifact", "records", "records_sha256");
        RequireDigest(payload.GetProperty("records_sha256"));
        RequireContentIdentity(payload.GetProperty("artifact"));
        RequireArray(payload.GetProperty("records"));
        foreach (JsonElement record in payload.GetProperty("records").EnumerateArray())
        {
            RequireFields(
                record,
                "name",
                "dtype_code",
                "shape_dimensions",
                "payload_offset_bytes",
                "payload_byte_count"
            );
            RequireArray(record.GetProperty("shape_dimensions"));
            RequireCount(record.GetProperty("payload_offset_bytes"));
            RequireCount(record.GetProperty("payload_byte_count"));
            foreach (JsonElement dimension in record.GetProperty("shape_dimensions").EnumerateArray())
            {
                RequireCount(dimension);
            }

            if (
                record.GetProperty("dtype_code").ValueKind != JsonValueKind.Number
                || !record.GetProperty("dtype_code").TryGetByte(out _)
            )
            {
                throw new JsonException("Snapshot dtype_code must be an unsigned-byte JSON integer.");
            }
        }

        RequireProducerShape(snapshot.GetProperty("producer_identity"));
    }

    internal static void RequireFields(JsonElement value, params string[] fields)
    {
        if (
            value.ValueKind != JsonValueKind.Object
            || !new HashSet<string>(fields, StringComparer.Ordinal).SetEquals(
                value.EnumerateObject().Select(property => property.Name)
            )
        )
        {
            throw new JsonException("Snapshot JSON object has unknown, missing or invalid fields.");
        }
    }

    internal static void RequireArray(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Array)
        {
            throw new JsonException("Snapshot JSON member must be an array.");
        }
    }

    internal static void RequireEqual(JsonElement actual, JsonElement expected, string role)
    {
        SnapshotJsonShape.RequireCompatible(actual, expected);
        RequireCanonicalEquality(actual, expected, role);
    }

    private static void RequireCanonicalEquality(JsonElement actual, JsonElement expected, string role)
    {
        if (
            !ProtocolJson
                .Canonicalize(JsonSerializer.SerializeToUtf8Bytes(actual))
                .AsSpan()
                .SequenceEqual(ProtocolJson.Canonicalize(JsonSerializer.SerializeToUtf8Bytes(expected)))
        )
        {
            throw new ArgumentException("Snapshot identity mismatch: " + role + ".");
        }
    }

    internal static void RequireContentIdentity(JsonElement value)
    {
        RequireFields(value, "name", "contract_id", "media_type", "byte_count", "sha256");
        foreach (string name in new[] { "name", "contract_id", "media_type" })
        {
            if (value.GetProperty(name).ValueKind != JsonValueKind.String)
            {
                throw new JsonException("Snapshot content identity fields must be strings.");
            }
        }
        if (
            !ArtifactIdentitySyntax.IsName(value.GetProperty("name").GetString())
            || !ArtifactIdentitySyntax.IsContractId(value.GetProperty("contract_id").GetString())
            || !ArtifactIdentitySyntax.IsMediaType(value.GetProperty("media_type").GetString())
        )
        {
            throw new JsonException("Snapshot content identity spelling is malformed.");
        }
        RequireDigest(value.GetProperty("sha256"));
        RequireCount(value.GetProperty("byte_count"));
    }

    internal static void RequireDigest(JsonElement value)
    {
        RequireDigest(value.ValueKind == JsonValueKind.String ? value.GetString() : null);
    }

    internal static void RequireDigest(string? digest)
    {
        if (!HexDigestFormat.IsLowerSha256(digest))
        {
            throw new JsonException("Snapshot SHA-256 identity is malformed.");
        }
    }

    internal static void RequireCount(JsonElement value)
    {
        RequireCount(value.ValueKind == JsonValueKind.String ? value.GetString() : null);
    }

    internal static void RequireCount(string? count)
    {
        if (
            !ulong.TryParse(count, NumberStyles.None, CultureInfo.InvariantCulture, out ulong parsed)
            || count != parsed.ToString(CultureInfo.InvariantCulture)
        )
        {
            throw new JsonException("Snapshot extent must be a canonical unsigned-decimal string.");
        }
    }
}

/// <summary>Checks recursive JSON shape compatibility before canonical identity comparison.</summary>
internal static class SnapshotJsonShape
{
    internal static void RequireCompatible(JsonElement actual, JsonElement expected)
    {
        bool booleans =
            actual.ValueKind is JsonValueKind.True or JsonValueKind.False
            && expected.ValueKind is JsonValueKind.True or JsonValueKind.False;
        if (actual.ValueKind != expected.ValueKind && !booleans)
        {
            throw new JsonException("Snapshot member has an invalid JSON type.");
        }

        if (expected.ValueKind == JsonValueKind.Object)
        {
            SnapshotJson.RequireFields(actual, [.. expected.EnumerateObject().Select(property => property.Name)]);
            foreach (JsonProperty property in expected.EnumerateObject())
            {
                RequireCompatible(actual.GetProperty(property.Name), property.Value);
            }
        }
        else if (expected.ValueKind == JsonValueKind.Array && expected.GetArrayLength() != 0)
        {
            foreach (JsonElement value in actual.EnumerateArray())
            {
                RequireCompatible(value, expected[0]);
            }
        }
    }
}
