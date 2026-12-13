using System;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Synthetic representation controls, never retained numerical answers or shipped roster resources.</summary>
internal static class SelftestInventoryTestData
{
    private static readonly string[] OptimizerGroups =
    [
        "master_parameters",
        "first_moments",
        "second_moments",
        "first_beta_product",
        "second_beta_product",
    ];

    // Authored semantic controls, not a stored original-policy generation or decision fingerprint.
    internal static readonly byte[] Payload = Encoding.UTF8.GetBytes(
        "{\"payload\":{\"tolerance_decision_id\":\"TOL-001\"}}"
    );
    internal static readonly string Digest = Convert.ToHexStringLower(SHA256.HashData(Payload));

    internal static JsonObject Document()
    {
        string[] common =
        [
            "dtype_scalar_conversion_kat",
            "initialization_kat",
            "normal_random_numbers_kat",
            "random_permutation_kat",
        ];
        JsonArray templates = RouteTemplates();
        JsonArray sources = RouteSources();
        return new JsonObject
        {
            ["contract_id"] = ProtocolConstants.ContractId,
            ["artifact_set_kind"] = "selftest_fixture_inventory",
            ["generation_identity"] = Generation(),
            ["common_rows"] = new JsonArray([
                .. common.Select(name =>
                    (JsonNode)Row(
                        name,
                        name switch
                        {
                            "dtype_scalar_conversion_kat" => "kamerton:scalar_conversion_kat:1.0",
                            "initialization_kat" => "kamerton:initialization:1.0",
                            _ => ProtocolConstants.ContractId,
                        },
                        new JsonObject { ["kind"] = "exact_bytes", ["expected_sha256"] = Digest }
                    )
                ),
            ]),
            ["common_output_encoding"] = new JsonObject
            {
                ["dtype_scalar_conversion_kat"] = "little_endian_words_utf8_route_order_retained_vector_order",
                ["initialization_kat"] = "retained_parameter_tensorpack",
                ["normal_random_numbers_kat"] = "binary32_little_endian_vector_order",
                ["random_permutation_kat"] = "uint32_little_endian_vector_order",
            },
            ["artifacts"] = new JsonArray(Artifact()),
            ["route_sources"] = sources,
            ["route_templates"] = templates,
            ["retained_suite"] = new JsonObject
            {
                ["root"] = "docs/evidence/goldens/v1",
                ["manifest"] = new JsonObject
                {
                    ["path"] = "docs/evidence/goldens/v1/objects/sha256/" + Digest[..2] + "/" + Digest,
                    ["byte_count"] = Payload.Length,
                    ["sha256"] = Digest,
                },
            },
        };
    }

    /// <summary>The graph and optimizer row templates, once per numeric mode.</summary>
    private static JsonArray RouteTemplates()
    {
        JsonArray templates = [];
        foreach (string fixture in new[] { "graph_case1a_forward_backward", "optimizer_apply_kat" })
        {
            foreach (string mode in new[] { "bf16", "fp32" })
            {
                templates.Add(
                    new JsonObject
                    {
                        ["numeric_mode"] = mode,
                        ["row"] = Row(
                            fixture,
                            ProtocolConstants.ContractId,
                            fixture == "graph_case1a_forward_backward" ? Graph() : Optimizer()
                        ),
                    }
                );
            }
        }
        return templates;
    }

    /// <summary>One manifest source per retained roster and numeric mode.</summary>
    private static JsonArray RouteSources()
    {
        JsonArray sources = [];
        foreach (string id in new[] { "1a", "2a", "2b", "3" })
        {
            foreach (string mode in new[] { "bf16", "fp32" })
            {
                sources.Add(
                    new JsonObject
                    {
                        ["roster_id"] = id,
                        ["numeric_mode"] = mode,
                        ["manifest"] = Artifact(),
                    }
                );
            }
        }
        return sources;
    }

    internal static SelftestFixtureInventory Authenticate(JsonObject document)
    {
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(document.ToJsonString()));
        return SelftestFixtureInventory.Authenticate(
            bytes,
            checked((ulong)bytes.Length),
            Convert.ToHexStringLower(SHA256.HashData(bytes)),
            _ => Payload
        );
    }

    private static JsonObject Generation()
    {
        return new JsonObject
        {
            ["canonical_numerics_id"] = "synthetic_control",
            ["generator_id"] = "synthetic_control",
            ["input_files"] = new JsonArray("spec/decisions/GRAPH-001.json", "spec/versions.json"),
            ["spec_versions"] = JsonNode.Parse(SnapshotVersions.ReadEmbedded().SpecVersions.GetRawText()),
            ["file_format_versions"] = JsonNode.Parse(SnapshotVersions.ReadEmbedded().FileFormatVersions.GetRawText()),
            ["protocol_versions"] = JsonNode.Parse(SnapshotVersions.ReadEmbedded().ProtocolVersions.GetRawText()),
        };
    }

    private static JsonObject Row(string name, string contract, JsonObject comparison)
    {
        return new JsonObject
        {
            ["fixture_id"] = name,
            ["purpose"] = name,
            ["contract_id"] = contract,
            ["input_sha256"] = Digest,
            ["comparison"] = comparison,
        };
    }

    internal static JsonObject Artifact()
    {
        return new JsonObject
        {
            ["role"] = "synthetic_control",
            ["contract_id"] = "kamerton:case_manifest:1.0",
            ["media_type"] = "application/json",
            ["path"] = "objects/sha256/" + Digest[..2] + "/" + Digest,
            ["byte_count"] = Payload.Length.ToString(System.Globalization.CultureInfo.InvariantCulture),
            ["sha256"] = Digest,
            ["provenance"] = new JsonObject
            {
                ["input_sha256"] = new JsonArray(Digest),
                ["producer_id"] = "synthetic_control",
                ["input_files"] = new JsonArray("spec/versions.json"),
            },
        };
    }

    private static JsonObject Comparison(string? phase)
    {
        JsonObject entry = new()
        {
            ["comparison_id"] = "synthetic_control",
            ["expected_pack_identity"] = new JsonObject
            {
                ["contract_id"] = "kamerton:tensorpack:1.0",
                ["media_type"] = "application/vnd.kamerton.tensorpack.v1",
                ["byte_count"] = Payload.Length.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["sha256"] = Digest,
            },
            ["tolerance_asset_identity"] = new JsonObject
            {
                ["contract_id"] = "kamerton:tolerance:1.0",
                ["byte_count"] = Payload.Length.ToString(System.Globalization.CultureInfo.InvariantCulture),
                ["sha256"] = Digest,
            },
            ["tolerance_decision"] = new JsonObject { ["decision_id"] = "TOL-001" },
        };
        if (phase is not null)
        {
            entry["phase"] = phase;
        }
        return entry;
    }

    private static JsonObject Graph()
    {
        return new JsonObject
        {
            ["kind"] = "numerical",
            ["comparisons"] = new JsonArray(Comparison("canonical_forward_v1"), Comparison("canonical_backward_v1")),
        };
    }

    private static JsonObject Optimizer()
    {
        JsonArray variants = [];
        foreach (string variant in new[] { "adamw32", "hybrid_blockwise_adamw8bit" })
        {
            JsonArray steps = [];
            foreach (string index in new[] { "1", "2", "3", "4" })
            {
                JsonArray groups =
                [
                    with([
                        .. OptimizerGroups.Select(group =>
                            (JsonNode)
                                new JsonObject { ["group"] = group, ["comparisons"] = new JsonArray(Comparison(null)) }
                        ),
                    ]),
                ];
                steps.Add(
                    new JsonObject
                    {
                        ["apply_index"] = index,
                        ["exact_update_count"] = index,
                        ["asset_version"] = "tol001_optimizer_apply_asset_v1",
                        ["groups"] = groups,
                        ["expected_state"] = new JsonObject
                        {
                            ["parameters"] = Artifact(),
                            ["optimizer_state"] = Artifact(),
                            ["optimizer_state_tensorpack"] = Artifact(),
                            ["neuron_reset_ledger"] = Artifact(),
                        },
                    }
                );
            }
            variants.Add(
                new JsonObject
                {
                    ["optimizer_variant"] = variant,
                    ["source_case_manifest"] = Artifact(),
                    ["steps"] = steps,
                }
            );
        }
        return new JsonObject { ["kind"] = "numerical", ["variants"] = variants };
    }
}
