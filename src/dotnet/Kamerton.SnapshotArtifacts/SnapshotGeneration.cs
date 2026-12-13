using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1.Configuration;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.SnapshotArtifacts;

/// <summary>Validates generator/input names and the consumer's actual semantic subset.</summary>
internal static class SnapshotGeneration
{
    private static readonly string[] Fields =
    [
        "canonical_numerics_id",
        "generator_id",
        "input_files",
        "spec_versions",
        "file_format_versions",
        "protocol_versions",
    ];

    internal static ConsumedVersions Validate(JsonElement generation)
    {
        SnapshotJson.RequireFields(generation, Fields);
        if (generation.EnumerateObject().Count() != Fields.Length)
        {
            throw new JsonException(
                "Generation metadata contains duplicate fields. Unambiguous generator inputs prevent "
                    + "different readers from selecting different provenance. Remove duplicate keys; do not keep the first value "
                    + "or add compatibility aliases. This canonical-input invariant is non-waivable."
            );
        }
        SnapshotVersions.ReadEmbedded().RequireGenerationCompatible(generation);
        foreach (string field in new[] { "canonical_numerics_id", "generator_id" })
        {
            _ = SelftestComparisonRecords.Identifier(generation.GetProperty(field));
        }
        SelftestComparisonRecords.InputFiles(generation.GetProperty("input_files"));
        return ConsumedVersions.FromRecord(generation);
    }
}
