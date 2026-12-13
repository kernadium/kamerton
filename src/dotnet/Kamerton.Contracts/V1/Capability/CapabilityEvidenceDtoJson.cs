using System.Collections.Generic;
using System.Text.Json;

namespace Kamerton.Contracts.V1.Capability;

/// <summary>Writes immutable capability DTO answers without making any engine decision.</summary>
internal static class CapabilityEvidenceDtoJson
{
    internal static void WriteDeviceKey(Utf8JsonWriter writer, CapabilityDeviceKey deviceKey)
    {
        writer.WritePropertyName("device_key");
        writer.WriteStartObject();
        writer.WriteString("backend_id", deviceKey.BackendId);
        writer.WriteString("device_id", deviceKey.DeviceId);
        writer.WriteString("engine_id", deviceKey.EngineId);
        writer.WriteString("provider_id", deviceKey.ProviderId);
        writer.WritePropertyName("target_identity");
        writer.WriteStartObject();
        writer.WriteString("scheme", deviceKey.TargetIdentity.Scheme);
        writer.WriteString("value", deviceKey.TargetIdentity.Value);
        writer.WriteEndObject();
        writer.WriteEndObject();
    }

    internal static void WriteDtypePredicates(Utf8JsonWriter writer, IReadOnlyList<DtypeCapabilityRow> dtypeRows)
    {
        writer.WritePropertyName("dtype_predicates");
        writer.WriteStartArray();
        foreach (DtypeCapabilityRow row in dtypeRows)
        {
            writer.WriteStartObject();
            writer.WriteString("dtype", row.Dtype);
            writer.WritePropertyName("library_accelerated");
            JsonSerializer.Serialize(writer, row.LibraryAccelerated);
            writer.WritePropertyName("native_matrix_core_on_this_device");
            JsonSerializer.Serialize(writer, row.NativeMatrixCoreOnThisDevice);
            writer.WritePropertyName("type_present");
            JsonSerializer.Serialize(writer, row.TypePresent);
            writer.WriteEndObject();
        }

        writer.WriteEndArray();
    }

    internal static void WriteProviderPredicate(Utf8JsonWriter writer, string predicateId, bool predicateValue)
    {
        writer.WriteStartObject();
        writer.WriteString("predicate_id", predicateId);
        writer.WriteBoolean("predicate_value", predicateValue);
        writer.WriteEndObject();
    }

    internal static void WriteNotExposedTopologyQueries(
        Utf8JsonWriter writer,
        IReadOnlyList<string> factIds,
        string reasonCode
    )
    {
        writer.WritePropertyName("topology_queries");
        writer.WriteStartArray();
        foreach (string factId in factIds)
        {
            writer.WriteStartObject();
            writer.WriteString("fact_id", factId);
            writer.WriteString("query_result", "not_exposed");
            writer.WriteString("reason_code", reasonCode);
            writer.WriteEndObject();
        }

        writer.WriteEndArray();
    }
}
