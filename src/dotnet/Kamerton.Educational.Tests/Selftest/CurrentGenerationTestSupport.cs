using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Configuration;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Authored parser inputs, not retained answers, approved asset pins or Git-source proof.</summary>
internal static class CurrentGenerationTestSupport
{
    internal static JsonObject Current()
    {
        ConsumedVersions meanings = ConsumedVersions.ReadCore();
        return new JsonObject
        {
            ["canonical_numerics_id"] = "authored_numerics_v1",
            ["generator_id"] = "authored_generator_v1",
            ["input_files"] = new JsonArray("spec/decisions/GRAPH-001.json", "spec/versions.json"),
            ["spec_versions"] = JsonNode.Parse(meanings.SpecVersions.GetRawText()),
            ["file_format_versions"] = JsonNode.Parse(meanings.FileFormatVersions.GetRawText()),
            ["protocol_versions"] = JsonNode.Parse(meanings.ProtocolVersions.GetRawText()),
        };
    }

    internal static JsonDocument Document(JsonObject value)
    {
        return JsonDocument.Parse(Bytes(value));
    }

    internal static byte[] Bytes(JsonObject value)
    {
        return ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(value.ToJsonString()));
    }

    internal static JsonObject Inventory(JsonObject generation)
    {
        return new JsonObject
        {
            ["contract_id"] = ProtocolConstants.ContractId,
            ["artifact_set_kind"] = "selftest_fixture_inventory",
            ["generation_identity"] = generation,
            ["common_rows"] = new JsonArray(),
            ["common_output_encoding"] = new JsonObject(),
            ["artifacts"] = new JsonArray(),
            ["retained_suite"] = new JsonObject(),
            ["route_sources"] = new JsonArray(),
            ["route_templates"] = new JsonArray(),
        };
    }
}
