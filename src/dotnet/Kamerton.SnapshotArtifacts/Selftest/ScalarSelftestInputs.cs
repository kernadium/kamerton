using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Security.Cryptography;
using System.Text.Json;

namespace Kamerton.SnapshotArtifacts.Selftest;

/// <summary>Backend-free scalar fixture inputs, kept separate from retained expected destination words.</summary>
internal static class ScalarSelftestInputs
{
    internal static IReadOnlyList<ScalarSelftestVector> Read(byte[] bytes, string sha256)
    {
        SnapshotJson.RequireDigest(sha256);
        if (Convert.ToHexStringLower(SHA256.HashData(bytes)) != sha256)
        {
            throw new JsonException("Scalar selftest input differs from its retained identity.");
        }
        using JsonDocument document = JsonDocument.Parse(bytes);
        JsonElement root = document.RootElement;
        SnapshotJson.RequireFields(
            root,
            "asset_id",
            "contract_id",
            "generation_identity",
            "golden_status",
            "negative_witnesses",
            "routes",
            "schema"
        );
        SelftestComparisonRecords.RequireText(root.GetProperty("contract_id"), "kamerton:scalar_conversion_kat:1.0");
        JsonElement routes = root.GetProperty("routes");
        SnapshotJson.RequireFields(routes, "fp64_to_bf16_direct_rne_v1", "fp64_to_fp32_direct_rne_v1");
        List<ScalarSelftestVector> inputs = [];
        foreach (JsonProperty route in routes.EnumerateObject().OrderBy(route => route.Name, StringComparer.Ordinal))
        {
            ReadRoute(route, inputs);
        }
        return inputs.AsReadOnly();
    }

    private static void ReadRoute(JsonProperty route, List<ScalarSelftestVector> inputs)
    {
        JsonElement value = route.Value;
        SnapshotJson.RequireFields(
            value,
            "destination_dtype",
            "intermediate_dtypes",
            "rounding",
            "route_id",
            "source_dtype",
            "vectors"
        );
        SelftestComparisonRecords.RequireText(value.GetProperty("route_id"), route.Name);
        SelftestComparisonRecords.RequireText(value.GetProperty("source_dtype"), "fp64");
        SelftestComparisonRecords.RequireText(value.GetProperty("rounding"), "round_to_nearest_ties_to_even");
        string destination = route.Name == "fp64_to_bf16_direct_rne_v1" ? "bf16" : "fp32";
        SelftestComparisonRecords.RequireText(value.GetProperty("destination_dtype"), destination);
        JsonElement intermediate = value.GetProperty("intermediate_dtypes");
        SnapshotJson.RequireArray(intermediate);
        JsonElement vectors = value.GetProperty("vectors");
        SnapshotJson.RequireArray(vectors);
        if (intermediate.GetArrayLength() != 0 || vectors.GetArrayLength() == 0)
        {
            throw new JsonException("Scalar selftest must contain nonempty direct-RNE route vectors.");
        }
        HashSet<string> identities = [with(StringComparer.Ordinal)];
        foreach (JsonElement vector in vectors.EnumerateArray())
        {
            SnapshotJson.RequireFields(vector, "case_id", "expected_destination_bits", "source_bits");
            string identity = SelftestComparisonRecords.Identifier(vector.GetProperty("case_id"));
            if (!identities.Add(identity))
            {
                throw new JsonException("Scalar selftest route vector identities must be unique.");
            }
            string source = SelftestComparisonRecords.Text(vector.GetProperty("source_bits"));
            if (source.Length != 16 || !source.All(character => character is >= '0' and <= '9' or >= 'a' and <= 'f'))
            {
                throw new JsonException(
                    "Scalar selftest sources require exactly sixteen lowercase hexadecimal digits."
                );
            }
            inputs.Add(
                new ScalarSelftestVector(
                    route.Name,
                    identity,
                    ulong.Parse(source, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture),
                    destination == "bf16"
                )
            );
        }
    }
}

/// <summary>Immutable scalar input with its retained route and row identity, never expected bits.</summary>
internal readonly record struct ScalarSelftestVector(string RouteId, string CaseId, ulong SourceBits, bool IsBFloat16);
