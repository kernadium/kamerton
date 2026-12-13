using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>
/// Authenticates the inventory's closed identity projections against build-consumed decisions and objects.
/// </summary>
internal static class SelftestInventoryIdentity
{
    internal static void Validate(
        JsonElement document,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        _ = SnapshotGeneration.Validate(document.GetProperty("generation_identity"));
        ValidateContents(document, read, authenticated);
    }

    private static void ValidateContents(
        JsonElement document,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        HashSet<string> digests = Artifacts(document.GetProperty("artifacts"), read, authenticated);
        foreach (JsonElement row in document.GetProperty("common_rows").EnumerateArray())
        {
            RequireMember(row.GetProperty("input_sha256"), digests);
            RequireMember(row.GetProperty("comparison").GetProperty("expected_sha256"), digests);
        }
        foreach (JsonElement template in document.GetProperty("route_templates").EnumerateArray())
        {
            RequireMember(template.GetProperty("row").GetProperty("input_sha256"), digests);
        }
        RouteSources(document.GetProperty("route_sources"), digests, read, authenticated);
        Encodings(document.GetProperty("common_output_encoding"));
        RetainedSuite(document.GetProperty("retained_suite"), read, authenticated);
    }

    private static HashSet<string> Artifacts(
        JsonElement artifacts,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        SnapshotJson.RequireArray(artifacts);
        List<string> paths = [];
        HashSet<string> digests = [with(StringComparer.Ordinal)];
        foreach (JsonElement artifact in artifacts.EnumerateArray())
        {
            SelftestComparisonRecords.Artifact(artifact, read, authenticated);
            paths.Add(artifact.GetProperty("path").GetString()!);
            digests.Add(artifact.GetProperty("sha256").GetString()!);
        }
        return
            paths.Count != 0
            && paths.SequenceEqual(paths.Distinct(StringComparer.Ordinal).Order(StringComparer.Ordinal))
            ? digests
            : throw new JsonException("Selftest artifact inventory must be nonempty, unique and ordered.");
    }

    private static void RouteSources(
        JsonElement sources,
        HashSet<string> digests,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        SnapshotJson.RequireArray(sources);
        List<string> pairs = [];
        foreach (JsonElement source in sources.EnumerateArray())
        {
            SnapshotJson.RequireFields(source, "roster_id", "numeric_mode", "manifest");
            pairs.Add(
                SelftestComparisonRecords.Text(source.GetProperty("roster_id"))
                    + "/"
                    + SelftestComparisonRecords.Text(source.GetProperty("numeric_mode"))
            );
            JsonElement manifest = source.GetProperty("manifest");
            SelftestComparisonRecords.Artifact(manifest, read, authenticated);
            SelftestComparisonRecords.RequireText(manifest.GetProperty("contract_id"), "kamerton:case_manifest:1.0");
            RequireMember(manifest.GetProperty("sha256"), digests);
        }
        string[] expected = ["1a/bf16", "1a/fp32", "2a/bf16", "2a/fp32", "2b/bf16", "2b/fp32", "3/bf16", "3/fp32"];
        if (!pairs.SequenceEqual(expected))
        {
            throw new JsonException("Selftest retained route sources are incomplete or unordered.");
        }
    }

    private static void Encodings(JsonElement encodings)
    {
        SnapshotJson.RequireFields(
            encodings,
            "dtype_scalar_conversion_kat",
            "initialization_kat",
            "normal_random_numbers_kat",
            "random_permutation_kat"
        );
        SelftestComparisonRecords.RequireText(
            encodings.GetProperty("dtype_scalar_conversion_kat"),
            "little_endian_words_utf8_route_order_retained_vector_order"
        );
        SelftestComparisonRecords.RequireText(
            encodings.GetProperty("initialization_kat"),
            "retained_parameter_tensorpack"
        );
        SelftestComparisonRecords.RequireText(
            encodings.GetProperty("normal_random_numbers_kat"),
            "binary32_little_endian_vector_order"
        );
        SelftestComparisonRecords.RequireText(
            encodings.GetProperty("random_permutation_kat"),
            "uint32_little_endian_vector_order"
        );
    }

    private static void RetainedSuite(
        JsonElement retained,
        Func<string, byte[]> read,
        Dictionary<string, byte[]> authenticated
    )
    {
        SnapshotJson.RequireFields(retained, "root", "manifest");
        const string Root = "docs/evidence/goldens/v1";
        SelftestComparisonRecords.RequireText(retained.GetProperty("root"), Root);
        JsonElement locator = retained.GetProperty("manifest");
        SnapshotJson.RequireFields(locator, "path", "byte_count", "sha256");
        SnapshotJson.RequireDigest(locator.GetProperty("sha256"));
        string digest = locator.GetProperty("sha256").GetString()!;
        SelftestComparisonRecords.RequireText(
            locator.GetProperty("path"),
            Root + "/objects/sha256/" + digest[..2] + "/" + digest
        );
        JsonElement count = locator.GetProperty("byte_count");
        if (count.ValueKind != JsonValueKind.Number || !count.TryGetUInt64(out ulong length) || length == 0)
        {
            throw new JsonException("Selftest retained suite byte count must be a positive JSON integer.");
        }
        byte[] bytes = SelftestComparisonRecords.ReadAuthenticated(digest, read, authenticated);
        if (checked((ulong)bytes.LongLength) != length)
        {
            throw new JsonException("Selftest retained suite identity mismatch.");
        }
    }

    private static void RequireMember(JsonElement value, HashSet<string> digests)
    {
        SnapshotJson.RequireDigest(value);
        if (!digests.Contains(value.GetString()!))
        {
            throw new JsonException("Selftest inventory omits a required retained object.");
        }
    }
}
