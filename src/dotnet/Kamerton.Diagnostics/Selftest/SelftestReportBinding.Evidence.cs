using System;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics.Selftest;

internal static partial class SelftestReportBinding
{
    internal static bool HasClosedExecutionEvidence(EngineReport report, Func<DeclaredSelftestRoster> readRoster)
    {
        if (!TryReadClosedExecutionEvidence(report, out JsonElement evidence))
        {
            return false;
        }
        try
        {
            SnapshotJson.RequireFields(evidence, "fixture_roster_sha256", "results");
            DeclaredSelftestRoster roster = readRoster();
            if (!roster.AdmittedRoutes.Contains(report.ResolvedExecution))
            {
                return false;
            }
            SelftestComparisonRecords.RequireText(evidence.GetProperty("fixture_roster_sha256"), roster.Sha256);
            JsonElement rows = evidence.GetProperty("results");
            SnapshotJson.RequireArray(rows);
            string suffix = "__" + SelftestComparisonRecords.RouteSha256(report.ResolvedExecution!);
            string[] expectedIds =
            [
                "dtype_scalar_conversion_kat",
                "initialization_kat",
                "normal_random_numbers_kat",
                "random_permutation_kat",
                "graph_case1a_forward_backward" + suffix,
                "optimizer_apply_kat" + suffix,
            ];
            if (
                !rows.EnumerateArray()
                    .Select(row => SelftestComparisonRecords.Text(row.GetProperty("fixture_id")))
                    .SequenceEqual(expectedIds.Order(StringComparer.Ordinal))
            )
            {
                return false;
            }
            JsonElement[] declared =
            [
                .. roster
                    .Rows.EnumerateArray()
                    .Where(row =>
                        row.GetProperty("comparison").GetProperty("kind").GetString() == "exact_bytes"
                        || row.GetProperty("fixture_id").GetString()!.EndsWith(suffix, StringComparison.Ordinal)
                    ),
            ];
            bool allPassed = true;
            int index = 0;
            foreach (JsonElement row in rows.EnumerateArray())
            {
                SnapshotJson.RequireFields(
                    row,
                    "fixture_id",
                    "comparison_kind",
                    "expected_identity",
                    "observed_identity",
                    "comparison_evidence",
                    "verdict"
                );
                string verdict = SelftestComparisonRecords.Text(row.GetProperty("verdict"));
                if (verdict is not ("passed" or "failed" or "no_evidence"))
                {
                    return false;
                }
                allPassed &= verdict == "passed";
                ValidatePublishedRow(row, declared[index++]);
            }
            return !allPassed;
        }
        catch (Exception error)
            when (error
                    is JsonException
                        or ArgumentException
                        or InvalidOperationException
                        or System.Collections.Generic.KeyNotFoundException
                        or System.IO.IOException
                        or OverflowException
            )
        {
            return false;
        }
    }

    private static bool TryReadClosedExecutionEvidence(EngineReport report, out JsonElement evidence)
    {
        evidence = default;
        return HasFailedSelftestOutcome(report)
            && report.RequestedExecution == report.ResolvedExecution
            && report.Provenance.ValueKind == JsonValueKind.Object
            && report.Provenance.TryGetProperty("selftest", out evidence)
            && evidence.ValueKind == JsonValueKind.Object;
    }

    private static bool HasFailedSelftestOutcome(EngineReport report)
    {
        return report.Verb == "selftest"
            && report.Inputs.Count == 0
            && report.Outputs.Count == 0
            && report.Refusal is null
            && report.Error?.ReasonCode == "selftest_failed"
            && report.Status == ProtocolConstants.FailedStatus
            && report.ExitCode == ProtocolConstants.FailedExitCode;
    }

    /// <summary>An exact-bytes row: both identities, their digests, the declared expectation and the verdict.</summary>
    private static void ValidatePublishedExactRow(JsonElement row, JsonElement comparison, JsonElement declaration)
    {
        SnapshotJson.RequireFields(comparison, "expected_sha256", "observed_sha256");
        ValidatePublishedIdentity(row.GetProperty("expected_identity"));
        ValidatePublishedIdentity(row.GetProperty("observed_identity"));
        SnapshotJson.RequireEqual(
            comparison.GetProperty("expected_sha256"),
            row.GetProperty("expected_identity").GetProperty("sha256"),
            "expected selftest content"
        );
        SnapshotJson.RequireEqual(
            comparison.GetProperty("observed_sha256"),
            row.GetProperty("observed_identity").GetProperty("sha256"),
            "observed selftest content"
        );
        SelftestComparisonRecords.RequireText(
            comparison.GetProperty("expected_sha256"),
            declaration.GetProperty("expected_sha256").GetString()!
        );
        (string name, string contract, string media) = SelftestContentIdentity.CommonRole(
            row.GetProperty("fixture_id").GetString()!
        );
        RequirePublishedRole(row.GetProperty("expected_identity"), name, contract, media);
        RequirePublishedRole(row.GetProperty("observed_identity"), name, contract, media);
        bool equal =
            comparison.GetProperty("expected_sha256").GetString()
            == comparison.GetProperty("observed_sha256").GetString();
        SelftestComparisonRecords.RequireText(row.GetProperty("verdict"), equal ? "passed" : "failed");
    }

    private static void ValidatePublishedRow(JsonElement row, JsonElement declared)
    {
        bool exact = row.GetProperty("comparison_kind").GetString() == "exact_bytes";
        JsonElement comparison = row.GetProperty("comparison_evidence");
        JsonElement declaration = declared.GetProperty("comparison");
        SelftestComparisonRecords.RequireText(
            row.GetProperty("comparison_kind"),
            declaration.GetProperty("kind").GetString()!
        );
        if (exact)
        {
            ValidatePublishedExactRow(row, comparison, declaration);
            return;
        }
        SelftestComparisonRecords.RequireText(row.GetProperty("comparison_kind"), "numerical");
        SnapshotJson.RequireFields(comparison, "declared_comparison", "results");
        SnapshotJson.RequireEqual(
            comparison.GetProperty("declared_comparison"),
            declaration,
            "completed selftest declaration"
        );
        int packCount = row.GetProperty("fixture_id").GetString()!.StartsWith("graph_case1a_", StringComparison.Ordinal)
            ? 2
            : 16;
        foreach (string side in new[] { "expected_identity", "observed_identity" })
        {
            JsonElement identities = row.GetProperty(side);
            SnapshotJson.RequireArray(identities);
            if (identities.GetArrayLength() != packCount)
            {
                throw new JsonException("Numerical selftest evidence requires every compared pack identity.");
            }
            foreach (JsonElement identity in identities.EnumerateArray())
            {
                ValidatePublishedIdentity(identity);
            }
        }
        JsonElement results = comparison.GetProperty("results");
        SnapshotJson.RequireArray(results);
        if (results.GetArrayLength() != (packCount == 2 ? 2 : 8))
        {
            throw new JsonException("Numerical selftest evidence requires each retained phase or optimizer apply.");
        }
        string[] statuses = [.. results.EnumerateArray().Select(ValidatePublishedResult)];
        string verdict =
            statuses.All(status => status == "pass") ? "passed"
            : statuses.Contains("fail", StringComparer.Ordinal) ? "failed"
            : "no_evidence";
        SelftestComparisonRecords.RequireText(row.GetProperty("verdict"), verdict);
        SelftestExecutionRowResult captured = new(row.GetProperty("fixture_id").GetString()!, null, new([]))
        {
            ExpectedIdentities = new(
                row.GetProperty("expected_identity")
                    .EnumerateArray()
                    .Select(identity => JsonSerializer.Deserialize<SelftestContentIdentity>(identity.GetRawText())!)
            ),
            ObservedIdentities = new(
                row.GetProperty("observed_identity")
                    .EnumerateArray()
                    .Select(identity => JsonSerializer.Deserialize<SelftestContentIdentity>(identity.GetRawText())!)
            ),
        };
        ValidateIdentities(captured, declared, false);
    }

    private static void RequirePublishedRole(JsonElement identity, string name, string contractId, string mediaType)
    {
        SelftestComparisonRecords.RequireText(identity.GetProperty("name"), name);
        SelftestComparisonRecords.RequireText(identity.GetProperty("contract_id"), contractId);
        SelftestComparisonRecords.RequireText(identity.GetProperty("media_type"), mediaType);
    }

    private static void ValidatePublishedIdentity(JsonElement identity)
    {
        SnapshotJson.RequireFields(identity, "name", "contract_id", "media_type", "byte_count", "sha256");
        SnapshotJson.RequireDigest(identity.GetProperty("sha256"));
        SnapshotJson.RequireCount(identity.GetProperty("byte_count"));
        if (
            !ArtifactIdentitySyntax.IsName(identity.GetProperty("name").GetString())
            || !ArtifactIdentitySyntax.IsContractId(identity.GetProperty("contract_id").GetString())
            || !ArtifactIdentitySyntax.IsMediaType(identity.GetProperty("media_type").GetString())
        )
        {
            throw new JsonException("Selftest compared content must carry its exact payload-role triple.");
        }
    }
}
