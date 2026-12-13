using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Immutable authenticated template inventory, separate from any engine's admitted route policy.</summary>
internal sealed class SelftestFixtureInventory
{
    private static readonly Lazy<SelftestFixtureInventory> CurrentInventory = new(() =>
        DeclaredSelftestRoster.ReadEmbeddedInventory(typeof(SelftestFixtureInventory).Assembly)
    );
    private readonly JsonElement commonRows;
    private readonly JsonElement templates;
    private readonly JsonElement retainedSuite;
    private readonly Func<string, byte[]> read;
    private readonly Dictionary<string, byte[]> authenticated;
    private readonly Dictionary<string, string> assetPolicies;

    internal static SelftestFixtureInventory Current => CurrentInventory.Value;

    private SelftestFixtureInventory(
        JsonElement document,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        commonRows = document.GetProperty("common_rows").Clone();
        templates = document.GetProperty("route_templates").Clone();
        retainedSuite = document.GetProperty("retained_suite").Clone();
        this.read = read;
        this.authenticated = authenticated;
        this.assetPolicies = assetPolicies;
    }

    internal static SelftestFixtureInventory Authenticate(
        byte[] bytes,
        ulong byteCount,
        string sha256,
        Func<string, byte[]> read
    )
    {
        try
        {
            // One call-local cache owns exact verified bytes, not provider buffers or 'already hashed' flags.
            Dictionary<string, byte[]> objects = [with(StringComparer.Ordinal)];
            return AuthenticateDocument((byte[])bytes.Clone(), byteCount, sha256, read, objects);
        }
        catch (Exception error) when (error is InvalidOperationException or KeyNotFoundException or ArgumentException)
        {
            throw new JsonException("Malformed retained selftest inventory.", error);
        }
    }

    private static SelftestFixtureInventory AuthenticateDocument(
        byte[] bytes,
        ulong byteCount,
        string sha256,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        if (
            checked((ulong)bytes.LongLength) != byteCount
            || Convert.ToHexStringLower(SHA256.HashData(bytes)) != sha256
            || !bytes.AsSpan().SequenceEqual(ProtocolJson.Canonicalize(bytes))
        )
        {
            throw new JsonException("Selftest inventory is not its authenticated canonical bytes.");
        }
        using JsonDocument parsed = JsonDocument.Parse(bytes);
        JsonElement document = parsed.RootElement;
        SnapshotJson.RequireFields(
            document,
            "contract_id",
            "artifact_set_kind",
            "generation_identity",
            "common_rows",
            "common_output_encoding",
            "artifacts",
            "retained_suite",
            "route_sources",
            "route_templates"
        );
        SelftestComparisonRecords.RequireText(document.GetProperty("contract_id"), ProtocolConstants.ContractId);
        SelftestComparisonRecords.RequireText(document.GetProperty("artifact_set_kind"), "selftest_fixture_inventory");
        SelftestInventoryIdentity.Validate(document, read, authenticated);
        byte[] common = Encoding.UTF8.GetBytes(document.GetProperty("common_rows").GetRawText());
        DeclaredSelftestRoster.ValidateCommonRows(common, read, authenticated);
        Dictionary<string, string> assetPolicies = [with(StringComparer.Ordinal)];
        ValidateTemplates(document.GetProperty("route_templates"), read, authenticated, assetPolicies);
        return new SelftestFixtureInventory(document, read, authenticated, assetPolicies);
    }

    internal DeclaredSelftestRoster Expand(IReadOnlyList<ExecutionConfiguration> routes)
    {
        JsonArray rows = JsonNode.Parse(commonRows.GetRawText())!.AsArray();
        foreach (ExecutionConfiguration route in routes)
        {
            string digest = SelftestComparisonRecords.RouteSha256(route);
            JsonElement[] selected =
            [
                .. templates
                    .EnumerateArray()
                    .Where(template => template.GetProperty("numeric_mode").GetString() == route.ComputeDtype),
            ];
            if (selected.Length != 2)
            {
                throw new JsonException("An admitted engine route has no complete retained template pair.");
            }
            foreach (JsonElement template in selected)
            {
                JsonObject row = JsonNode.Parse(template.GetProperty("row").GetRawText())!.AsObject();
                row["fixture_id"] = row["fixture_id"]!.GetValue<string>() + "__" + digest;
                row["comparison"]!["admitted_route"] = JsonSerializer.SerializeToNode(route);
                rows.Add(row);
            }
        }
        JsonArray ordered =
        [
            .. rows.OrderBy(row => row!["fixture_id"]!.GetValue<string>(), StringComparer.Ordinal)
                .Select(row => row!.DeepClone()),
        ];
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(ordered.ToJsonString()));
        lock (authenticated)
        {
            return DeclaredSelftestRoster.Authenticate(bytes, routes, read, authenticated, assetPolicies);
        }
    }

    internal byte[] ReadObject(string digest)
    {
        lock (authenticated)
        {
            return SelftestComparisonRecords.ReadAuthenticated(digest, read, authenticated);
        }
    }

    internal RetainedSelftestArtifact ReadCommonInput(string purpose)
    {
        JsonElement row = CommonRow(purpose);
        string digest = row.GetProperty("input_sha256").GetString()!;
        byte[] bytes = ReadObject(digest);
        return new(
            new ArtifactReference(
                purpose,
                row.GetProperty("contract_id").GetString()!,
                "application/json",
                "objects/sha256/" + digest[..2] + "/" + digest,
                bytes.LongLength.ToString(CultureInfo.InvariantCulture),
                digest
            ),
            bytes
        );
    }

    private JsonElement CommonRow(string purpose)
    {
        JsonElement[] selected =
        [
            .. commonRows.EnumerateArray().Where(row => row.GetProperty("purpose").GetString() == purpose),
        ];
        if (selected.Length != 1)
        {
            throw new JsonException(
                "The current inventory must identify exactly one common fixture for "
                    + purpose
                    + ". Unique semantic selection prevents stale or substituted test inputs. Select a declared purpose and regenerate "
                    + "the inventory if its inputs changed; do not restore literal hashes or choose the first match. "
                    + "This runtime integrity invariant is non-waivable."
            );
        }
        return selected[0];
    }

    internal RetainedSelftestArtifact ReadCaseManifest(string rosterId, string numericMode)
    {
        using JsonDocument suite = JsonDocument.Parse(
            ReadObject(retainedSuite.GetProperty("manifest").GetProperty("sha256").GetString()!)
        );
        JsonElement[] selected =
        [
            .. suite
                .RootElement.GetProperty("cases")
                .EnumerateArray()
                .Where(row =>
                    row.GetProperty("roster_id").GetString() == rosterId
                    && row.GetProperty("numeric_mode").GetString() == numericMode
                ),
        ];
        if (selected.Length != 1)
        {
            throw new JsonException(
                "The current suite must identify exactly one case for roster "
                    + rosterId
                    + " and mode "
                    + numericMode
                    + ". Unique semantic selection prevents stale or substituted scenario inputs. Select a declared pair and regenerate "
                    + "the suite if its inputs changed; do not restore literal hashes or choose the first match. "
                    + "This runtime integrity invariant is non-waivable."
            );
        }
        JsonElement manifest = selected[0].GetProperty("manifest");
        lock (authenticated)
        {
            SelftestComparisonRecords.Artifact(manifest, read, authenticated);
        }
        ArtifactReference identity = new(
            "case_manifest",
            manifest.GetProperty("contract_id").GetString()!,
            manifest.GetProperty("media_type").GetString()!,
            manifest.GetProperty("path").GetString()!,
            manifest.GetProperty("byte_count").GetString()!,
            manifest.GetProperty("sha256").GetString()!
        );
        return new(identity, ReadObject(identity.Sha256));
    }

    internal RetainedSelftestArtifact ReadEnvelopeCatalog()
    {
        using JsonDocument suite = JsonDocument.Parse(
            ReadObject(retainedSuite.GetProperty("manifest").GetProperty("sha256").GetString()!)
        );
        JsonElement[] catalogs =
        [
            .. suite
                .RootElement.GetProperty("outputs")
                .EnumerateArray()
                .Where(output => output.GetProperty("role").GetString() == "elementary_envelope_catalog_v1"),
        ];
        if (catalogs.Length != 1)
        {
            throw new JsonException("The retained suite must identify exactly one elementary envelope catalog.");
        }
        JsonElement catalog = catalogs[0];
        ArtifactReference identity = new(
            "elementary_envelope_catalog_v1",
            catalog.GetProperty("contract_id").GetString()!,
            catalog.GetProperty("media_type").GetString()!,
            catalog.GetProperty("path").GetString()!,
            catalog.GetProperty("byte_count").GetString()!,
            catalog.GetProperty("sha256").GetString()!
        );
        return new(identity, ReadObject(identity.Sha256));
    }

    private static void ValidateTemplates(
        JsonElement templates,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated,
        Dictionary<string, string> assetPolicies
    )
    {
        SnapshotJson.RequireArray(templates);
        List<string> keys = [];
        foreach (JsonElement template in templates.EnumerateArray())
        {
            SnapshotJson.RequireFields(template, "numeric_mode", "row");
            JsonElement row = template.GetProperty("row");
            SnapshotJson.RequireFields(row, "fixture_id", "purpose", "contract_id", "input_sha256", "comparison");
            string name = SelftestComparisonRecords.Text(row.GetProperty("fixture_id"));
            keys.Add(name + "/" + SelftestComparisonRecords.Text(template.GetProperty("numeric_mode")));
            SelftestComparisonRecords.RequireText(row.GetProperty("purpose"), name);
            SelftestComparisonRecords.RequireText(row.GetProperty("contract_id"), ProtocolConstants.ContractId);
            SnapshotJson.RequireDigest(row.GetProperty("input_sha256"));
            string input = row.GetProperty("input_sha256").GetString()!;
            _ = SelftestComparisonRecords.ReadAuthenticated(input, read, authenticated);
            SelftestComparisonRecords.Validate(
                row.GetProperty("comparison"),
                name == "graph_case1a_forward_backward",
                read,
                authenticated,
                assetPolicies
            );
        }
        string[] expected =
        [
            "graph_case1a_forward_backward/bf16",
            "graph_case1a_forward_backward/fp32",
            "optimizer_apply_kat/bf16",
            "optimizer_apply_kat/fp32",
        ];
        if (!keys.SequenceEqual(expected))
        {
            throw new JsonException("Selftest templates must contain the exact ordered two-by-two inventory.");
        }
    }
}
