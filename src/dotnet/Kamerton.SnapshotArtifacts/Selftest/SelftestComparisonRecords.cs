using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Authenticates retained numerical comparison declarations; never computes a verdict.</summary>
internal static partial class SelftestComparisonRecords
{
    internal static string RouteSha256(ExecutionConfiguration route)
    {
        return ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(route));
    }

    internal static bool IsIdentifier(string text)
    {
        return !string.IsNullOrEmpty(text)
            && text[0] is >= 'a' and <= 'z' or >= '0' and <= '9'
            && text.All(character => character is >= 'a' and <= 'z' or >= '0' and <= '9' or '_' or '.' or '-');
    }

    internal static void Validate(
        JsonElement comparison,
        bool graph,
        Func<string, byte[]> read,
        Dictionary<string, byte[]>? authenticated = null,
        Dictionary<string, string>? assetPolicies = null
    )
    {
        authenticated ??= [with(StringComparer.Ordinal)];
        assetPolicies ??= [with(StringComparer.Ordinal)];
        SnapshotJson.RequireFields(comparison, "kind", graph ? "comparisons" : "variants");
        RequireText(comparison.GetProperty("kind"), "numerical");
        if (graph)
        {
            Comparisons(comparison.GetProperty("comparisons"), true, read, authenticated, assetPolicies);
            return;
        }
        JsonElement variants = comparison.GetProperty("variants");
        RequireOrder(variants, "optimizer_variant", ["adamw32", "hybrid_blockwise_adamw8bit"]);
        foreach (JsonElement variant in variants.EnumerateArray())
        {
            SnapshotJson.RequireFields(variant, "optimizer_variant", "source_case_manifest", "steps");
            Artifact(variant.GetProperty("source_case_manifest"), read, authenticated);
            RequireText(
                variant.GetProperty("source_case_manifest").GetProperty("contract_id"),
                "kamerton:case_manifest:1.0"
            );
            Steps(variant.GetProperty("steps"), read, authenticated, assetPolicies);
        }
    }

    private static void Steps(
        JsonElement steps,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        RequireOrder(steps, "apply_index", ["1", "2", "3", "4"]);
        foreach (JsonElement step in steps.EnumerateArray())
        {
            SnapshotJson.RequireFields(
                step,
                "apply_index",
                "asset_version",
                "groups",
                "exact_update_count",
                "expected_state"
            );
            RequireText(step.GetProperty("asset_version"), "tol001_optimizer_apply_asset_v1");
            RequireText(step.GetProperty("exact_update_count"), Text(step.GetProperty("apply_index")));
            JsonElement groups = step.GetProperty("groups");
            RequireOrder(
                groups,
                "group",
                ["master_parameters", "first_moments", "second_moments", "first_beta_product", "second_beta_product"]
            );
            foreach (JsonElement group in groups.EnumerateArray())
            {
                SnapshotJson.RequireFields(group, "group", "comparisons");
                Comparisons(group.GetProperty("comparisons"), false, read, authenticated, assetPolicies);
            }
            JsonElement state = step.GetProperty("expected_state");
            SnapshotJson.RequireFields(
                state,
                "parameters",
                "optimizer_state",
                "optimizer_state_tensorpack",
                "neuron_reset_ledger"
            );
            foreach (JsonProperty artifact in state.EnumerateObject())
            {
                Artifact(artifact.Value, read, authenticated);
            }
        }
    }

    private static void Comparisons(
        JsonElement entries,
        bool graph,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        SnapshotJson.RequireArray(entries);
        if (entries.GetArrayLength() == 0)
        {
            throw new JsonException("Selftest comparisons must not be empty.");
        }
        HashSet<string> sites = [with(StringComparer.Ordinal)];
        foreach (JsonElement entry in entries.EnumerateArray())
        {
            string[] fields =
            [
                "comparison_id",
                "expected_pack_identity",
                "tolerance_asset_identity",
                "tolerance_decision",
            ];
            SnapshotJson.RequireFields(entry, graph ? [.. fields, "phase"] : fields);
            string phase = graph ? Text(entry.GetProperty("phase")) : "";
            if (graph && phase is not ("canonical_forward_v1" or "canonical_backward_v1"))
            {
                throw new JsonException("Unsupported selftest graph phase.");
            }
            if (!sites.Add(phase + "\0" + Text(entry.GetProperty("comparison_id"))))
            {
                throw new JsonException("Duplicate selftest comparison site.");
            }
            ComparisonIdentity(entry.GetProperty("expected_pack_identity"), true, read, authenticated);
            ComparisonIdentity(entry.GetProperty("tolerance_asset_identity"), false, read, authenticated);
            JsonElement decision = entry.GetProperty("tolerance_decision");
            SnapshotJson.RequireFields(decision, "decision_id");
            RequireText(decision.GetProperty("decision_id"), "TOL-001");
            string asset = Text(entry.GetProperty("tolerance_asset_identity").GetProperty("sha256"));
            if (AssetPolicy(asset, read, authenticated, assetPolicies) != "TOL-001")
            {
                throw new JsonException(
                    "Selftest comparison and authenticated tolerance asset identify different laws."
                );
            }
        }
    }

    private static string AssetPolicy(
        string asset,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        if (!assetPolicies.TryGetValue(asset, out string? policy))
        {
            using JsonDocument retained = JsonDocument.Parse(ReadAuthenticated(asset, read, authenticated));
            JsonElement payload = retained.RootElement.GetProperty("payload");
            RequireText(payload.GetProperty("tolerance_decision_id"), "TOL-001");
            policy = Text(payload.GetProperty("tolerance_decision_id"));
            assetPolicies.Add(asset, policy);
        }
        return policy;
    }

    private static void ComparisonIdentity(
        JsonElement identity,
        bool tensor,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        string[] fields = ["contract_id", "byte_count", "sha256"];
        SnapshotJson.RequireFields(identity, tensor ? [.. fields, "media_type"] : fields);
        RequireText(identity.GetProperty("contract_id"), tensor ? "kamerton:tensorpack:1.0" : "kamerton:tolerance:1.0");
        if (tensor)
        {
            RequireText(identity.GetProperty("media_type"), "application/vnd.kamerton.tensorpack.v1");
        }
        Payload(identity, read, authenticated);
    }

    internal static string Text(JsonElement value)
    {
        return value.ValueKind == JsonValueKind.String && !string.IsNullOrWhiteSpace(value.GetString())
            ? value.GetString()!
            : throw new JsonException("Selftest identity must be a nonempty string.");
    }

    internal static string Identifier(JsonElement value)
    {
        string text = Text(value);
        return IsIdentifier(text)
            ? text
            : throw new JsonException("Selftest identifier must use its canonical ASCII grammar.");
    }

    internal static void RequireText(JsonElement value, string expected)
    {
        if (Text(value) != expected)
        {
            throw new JsonException("Selftest identity differs from its retained declaration.");
        }
    }

    internal static void RequireOrder(JsonElement rows, string field, string[] expected)
    {
        SnapshotJson.RequireArray(rows);
        if (
            !rows.EnumerateArray()
                .Select(row =>
                    row.ValueKind == JsonValueKind.Object && row.TryGetProperty(field, out JsonElement value)
                        ? Text(value)
                        : throw new JsonException("Selftest row identity is missing.")
                )
                .SequenceEqual(expected)
        )
        {
            throw new JsonException("Selftest declaration inventory is incomplete or unordered.");
        }
    }
}
