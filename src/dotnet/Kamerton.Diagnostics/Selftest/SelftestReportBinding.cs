using System;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Diagnostics.Selftest;

/// <summary>Prepared inline selftest binding; neither executes engines nor activates a public dispatcher.</summary>
internal static partial class SelftestReportBinding
{
    internal static EngineReport Create(
        EngineRequest request,
        string requestSha256,
        ExecutionConfiguration route,
        DeclaredSelftestRoster roster,
        SelftestExecutionResult execution,
        JsonElement provenance
    )
    {
        RequireRequest(request, route, roster);
        string suffix = "__" + SelftestComparisonRecords.RouteSha256(route);
        JsonElement[] selected =
        [
            .. roster
                .Rows.EnumerateArray()
                .Where(row =>
                    row.GetProperty("comparison").GetProperty("kind").GetString() == "exact_bytes"
                    || row.GetProperty("fixture_id").GetString()!.EndsWith(suffix, StringComparison.Ordinal)
                ),
        ];
        // PROTOCOL-001 selected route: four common rows plus graph and optimizer rows.
        if (
            selected.Length != 6
            || !execution
                .Rows.Select(row => row.FixtureId)
                .SequenceEqual(selected.Select(row => row.GetProperty("fixture_id").GetString()))
        )
        {
            throw new JsonException(
                "A completed selftest report requires exactly four common and two selected-route rows in roster order."
            );
        }
        object[] rows = [.. execution.Rows.Select((row, index) => Project(row, selected[index]))];
        JsonObject envelope = JsonNode.Parse(provenance.GetRawText())!.AsObject();
        if (envelope["selftest"] is not null)
        {
            throw new JsonException("A selftest report cannot overwrite existing execution evidence.");
        }
        envelope["selftest"] = JsonSerializer.SerializeToNode(
            new { fixture_roster_sha256 = roster.Sha256, results = rows }
        );
        bool passed = execution.Passed;
        return new(
            ProtocolConstants.ContractId,
            request.RequestId,
            requestSha256,
            request.Verb,
            passed ? ProtocolConstants.SuccessStatus : ProtocolConstants.FailedStatus,
            passed ? ProtocolConstants.SuccessExitCode : ProtocolConstants.FailedExitCode,
            request.RequestedExecution,
            route,
            [],
            [],
            null,
            passed
                ? null
                : new ProtocolError(
                    "selftest_failed",
                    "At least one applicable selftest row failed or lacks numerical evidence."
                ),
            null,
            JsonSerializer.SerializeToElement(envelope)
        );
    }

    private static object Project(SelftestExecutionRowResult row, JsonElement declared)
    {
        bool exact = row.ExactBytesMatch.HasValue;
        // Derived: graph compares two phase packs; two optimizer variants × four applies × two packs = sixteen.
        int count =
            exact ? 1
            : declared.GetProperty("purpose").GetString() == "graph_case1a_forward_backward" ? 2
            : 16;
        RequireCaptured(row, declared, exact, count);
        ValidateIdentities(row, declared, exact);
        object expected = exact ? row.ExpectedIdentities[0] : row.ExpectedIdentities.ToArray();
        object observed = exact ? row.ObservedIdentities[0] : row.ObservedIdentities.ToArray();
        object evidence = exact
            ? new
            {
                expected_sha256 = row.ExpectedIdentities[0].Sha256,
                observed_sha256 = row.ObservedIdentities[0].Sha256,
            }
            : (object)
                new
                {
                    declared_comparison = declared.GetProperty("comparison"),
                    results = row
                        .NumericalComparisons.Select(result =>
                        {
                            using JsonDocument document = JsonDocument.Parse(ToleranceResultJson.Serialize(result));
                            return document.RootElement.Clone();
                        })
                        .ToArray(),
                };
        return new
        {
            fixture_id = row.FixtureId,
            comparison_kind = exact ? "exact_bytes" : "numerical",
            expected_identity = expected,
            observed_identity = observed,
            comparison_evidence = evidence,
            verdict = RowVerdict(row),
        };
    }

    private static void ValidateIdentities(SelftestExecutionRowResult row, JsonElement declared, bool exact)
    {
        JsonElement comparison = declared.GetProperty("comparison");
        JsonElement[] expected =
            exact ? []
            : comparison.TryGetProperty("comparisons", out JsonElement sites)
                ?
                [
                    .. sites
                        .EnumerateArray()
                        .GroupBy(site => site.GetProperty("phase").GetString())
                        .Select(group => group.First().GetProperty("expected_pack_identity")),
                ]
            :
            [
                .. comparison
                    .GetProperty("variants")
                    .EnumerateArray()
                    .SelectMany(variant => variant.GetProperty("steps").EnumerateArray())
                    .SelectMany(step =>
                        new[]
                        {
                            step.GetProperty("expected_state").GetProperty("parameters"),
                            step.GetProperty("expected_state").GetProperty("optimizer_state_tensorpack"),
                        }
                    ),
            ];
        for (int index = 0; index < row.ExpectedIdentities.Count; index++)
        {
            SelftestContentIdentity retained = row.ExpectedIdentities[index];
            SelftestContentIdentity actual = row.ObservedIdentities[index];
            if (
                exact
                && (retained.Name, retained.ContractId, retained.MediaType)
                    != SelftestContentIdentity.CommonRole(row.FixtureId)
            )
            {
                throw new JsonException(
                    "Exact row output must carry its selected triple, not a fixture input contract."
                );
            }
            if (!HasSameRole(retained, actual))
            {
                throw new JsonException(
                    "Expected and observed must carry the same lawful selected payload-role triple."
                );
            }
            foreach (SelftestContentIdentity identity in new[] { retained, actual })
            {
                SnapshotJson.RequireDigest(identity.Sha256);
                SnapshotJson.RequireCount(identity.ByteCount);
            }
            if (!exact && !MatchesDeclared(retained, expected[index]))
            {
                throw new JsonException(
                    "Numerical expected identities must identify the retained roster answer packs."
                );
            }
        }
    }

    private static void RequireRequest(
        EngineRequest request,
        ExecutionConfiguration route,
        DeclaredSelftestRoster roster
    )
    {
        if (
            request.Configuration.ValueKind != JsonValueKind.Object
            || request.Configuration.EnumerateObject().MoveNext()
            || request.Verb != "selftest"
            || request.Inputs.Count != 0
            || request.ExpectedOutputs.Count != 0
            || request.AllowSubstitution
            || request.RequestedExecution != route
            || !roster.AdmittedRoutes.Contains(route)
        )
        {
            throw new ArgumentException(
                "Prepared selftest report requires the exact empty request and admitted resolved route."
            );
        }
    }

    private static string RowVerdict(SelftestExecutionRowResult row)
    {
        if (row.Passed)
        {
            return "passed";
        }
        bool failed =
            row.ExactBytesMatch.HasValue
            || row.NumericalComparisons.Any(result => result is ToleranceComparisonVerdict { Status: "fail" });
        return failed ? "failed" : "no_evidence";
    }

    private static void RequireCaptured(SelftestExecutionRowResult row, JsonElement declared, bool exact, int count)
    {
        if (
            row.ExpectedIdentities.Count != count
            || row.ObservedIdentities.Count != count
            || exact != (declared.GetProperty("comparison").GetProperty("kind").GetString() == "exact_bytes")
        )
        {
            throw new JsonException(
                "Execution result must retain every actual compared pack, not input-wrapper or missing identities."
            );
        }
        bool complete = exact
            ? row.NumericalComparisons.Count == 0
                && row.ExpectedIdentities[0].Sha256
                    == declared.GetProperty("comparison").GetProperty("expected_sha256").GetString()
                && row.ExactBytesMatch == (row.ExpectedIdentities[0].Sha256 == row.ObservedIdentities[0].Sha256)
            : row.NumericalComparisons.Count == (count == 2 ? 2 : 8);
        if (!complete)
        {
            throw new JsonException(
                "Comparison outcomes must cover each pack and agree with exact payload identities."
            );
        }
    }

    private static bool HasSameRole(SelftestContentIdentity expected, SelftestContentIdentity observed)
    {
        return ArtifactIdentitySyntax.IsName(expected.Name)
            && expected.Name == observed.Name
            && expected.ContractId == observed.ContractId
            && expected.MediaType == observed.MediaType
            && ArtifactIdentitySyntax.IsContractId(expected.ContractId)
            && ArtifactIdentitySyntax.IsMediaType(expected.MediaType);
    }

    private static bool MatchesDeclared(SelftestContentIdentity expected, JsonElement declared)
    {
        return expected.Sha256 == declared.GetProperty("sha256").GetString()
            && expected.ByteCount == declared.GetProperty("byte_count").GetString()
            && expected.ContractId == declared.GetProperty("contract_id").GetString()
            && expected.MediaType == declared.GetProperty("media_type").GetString();
    }
}
