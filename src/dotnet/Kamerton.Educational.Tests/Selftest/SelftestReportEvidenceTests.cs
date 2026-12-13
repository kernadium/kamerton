using System;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>
/// Representation-only adjacent controls for the completed-report exemption; no numerical readiness claim.
/// </summary>
public sealed class SelftestReportEvidenceTests
{
    /// <summary>Only the complete, current declaration-bound missing-evidence shape qualifies.</summary>
    /// <param name="mutation">One adjacent change, or the unchanged shape control.</param>
    [Theory]
    [InlineData("accepted", Label = "complete-current-shape")]
    [InlineData("reason", Label = "unrelated-failure-reason")]
    [InlineData("empty", Label = "empty-selftest-object")]
    [InlineData("extra", Label = "unknown-evidence-member")]
    [InlineData("roster", Label = "foreign-roster-digest")]
    [InlineData("truncated", Label = "incomplete-row-closure")]
    [InlineData("verdict", Label = "invented-passing-row")]
    [InlineData("identity", Label = "foreign-payload-role")]
    [InlineData("declaration", Label = "changed-declared-comparison")]
    [InlineData("result", Label = "invented-passing-no-work")]
    public void ShouldAdmitCompletedFailureOnlyWhenEvidenceHasExactClosedShape(string mutation)
    {
        // Given: an explicitly synthetic completed-report shape bound to the real current declaration.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        EngineReport baseline = CreateShapeControl(roster);
        JsonObject provenance = JsonNode.Parse(baseline.Provenance.GetRawText())!.AsObject();
        JsonObject evidence = provenance["selftest"]!.AsObject();
        JsonArray rows = evidence["results"]!.AsArray();
        JsonObject numerical = rows.Single(row =>
                    row!["comparison_kind"]!.GetValue<string>() == "numerical"
                    && row["fixture_id"]!.GetValue<string>().StartsWith("graph_", StringComparison.Ordinal)
                )!
            .AsObject();
        ProtocolError error = baseline.Error!;
        if (mutation == "reason")
        {
            error = new("selftest_failed_after_admission", "Not a completed result.");
        }
        else if (mutation == "empty")
        {
            provenance["selftest"] = new JsonObject();
        }
        else
        {
            MutateEvidence(mutation, evidence, rows, numerical);
        }
        EngineReport candidate = new(
            baseline.ContractId,
            baseline.RequestId,
            baseline.RequestSha256,
            baseline.Verb,
            baseline.Status,
            baseline.ExitCode,
            baseline.RequestedExecution,
            baseline.ResolvedExecution,
            baseline.Inputs,
            baseline.Outputs,
            null,
            error,
            null,
            JsonSerializer.SerializeToElement(provenance)
        );

        // When: the same family-owned publication predicate checks this report, without engine execution.
        bool admitted = SelftestReportBinding.HasClosedExecutionEvidence(candidate, () => roster);

        // Then: only the unchanged complete shape obtains the narrow exception.
        Assert.Equal(mutation == "accepted", admitted);
    }

    private static void MutateEvidence(string mutation, JsonObject evidence, JsonArray rows, JsonObject numerical)
    {
        switch (mutation)
        {
            case "extra":
                evidence["ignored"] = true;
                break;
            case "roster":
                evidence["fixture_roster_sha256"] = new string('a', 64);
                break;
            case "truncated":
                rows.RemoveAt(rows.Count - 1);
                break;
            case "verdict":
                numerical["verdict"] = "passed";
                break;
            case "identity":
                rows[0]!["observed_identity"]!["contract_id"] = "kamerton:scalar_conversion_kat:1.0";
                break;
            case "declaration":
                numerical["comparison_evidence"]!["declared_comparison"]!["ignored"] = true;
                break;
            case "result":
                numerical["comparison_evidence"]!["results"]![0] = JsonSerializer.SerializeToNode(
                    new
                    {
                        status = "pass",
                        comparisons = Array.Empty<object>(),
                        exact_failure_reason_ids = Array.Empty<string>(),
                    }
                );
                break;
        }
    }

    internal static EngineReport CreateShapeControl(DeclaredSelftestRoster roster)
    {
        ExecutionConfiguration route = EducationalExecution.Float32Route;
        string suffix = "__" + SelftestComparisonRecords.RouteSha256(route);
        SelftestExecutionRowResult[] rows =
        [
            .. roster
                .Fixtures.Where(row => row.IsExact || row.FixtureId.EndsWith(suffix, StringComparison.Ordinal))
                .Select(ShapeRow),
        ];
        EngineRequest request = new(
            ProtocolConstants.ContractId,
            "shape-control",
            "selftest",
            "output",
            route,
            false,
            JsonSerializer.SerializeToElement(new { }),
            [],
            []
        );
        return SelftestReportBinding.Create(
            request,
            new string('a', 64),
            route,
            roster,
            new(new(rows)),
            GraphOperationReport.Provenance()
        );
    }

    private const string TensorPackContractId = "kamerton:tensorpack:1.0";
    private const string TensorPackMediaType = "application/vnd.kamerton.tensorpack.v1";

    private static readonly (string ByteCount, string Sha256)[] Float32GraphExpectedPacks =
    [
        ("3392", "910c99b72386a4ca22a4621d427881907801170041e36b65e3a8c1776e71715c"),
        ("297600", "8de24d02070ae43ca8cfff70de14f49dccb036295a36cbeb2f68435ff6111fcf"),
    ];

    private static readonly (string ByteCount, string Sha256)[] Float32OptimizerExpectedPacks =
    [
        ("427392", "59cbb1454b92f810d690725d3100379b4e55ae3b38b8d47bd59ae5ff45a5e154"),
        ("862336", "ab0e5c890222c57f7e476ae18f2a6ba48eae5a43546c1bbeb7849ec1517f30d9"),
        ("427392", "6c622a0ed09e79c98bdacb8cf2157aab8fd4d8cffaba1c9a52040d880d61b322"),
        ("862336", "cc4969db23e5173e51937cffa83bfef3773010e46d9829f68ef7baf25aaeaaa7"),
        ("427392", "b347dc92f9410b5f8d6ad0342924cf9c62087ce1c040d814db7ffc6dc2370513"),
        ("862336", "3a676278a449e2286b2ed4e493205112a319691900e8b971adbbfc116b6d2ec6"),
        ("427392", "5a9865815ef4e6f1709e0ff628673951d319d29af3361a218bcad86696e54413"),
        ("862336", "9ac16629c2db1d3e90e0ce1ea4a7553b19cdcec35f5d4de7f6865a585b106d16"),
        ("296128", "9c8ec709ab4300dee9629ca850d3b78730b65865394e40894bcb44468ea289da"),
        ("186048", "400f1a2077bae01157b3692c51598ffa3c4d29427a10c68d10c375f6dcfb3d90"),
        ("296128", "f7baac681602ba912a01034950806fe3237b7a2f06270c8c2c4ca421e2ca41e4"),
        ("186048", "7d99ea48f3863f321c4a12c511573509a3eeed234f3b1eadd9d8093fd53dab7c"),
        ("296128", "7af14a5e2cde85c147217c8d270ed632c08be2093e77819c80be3cc62ac67eac"),
        ("186048", "08ca99956bf0176a64754f3a4e90c1c144e466cc5c0b69a467d7b264202b15cf"),
        ("296128", "93450871d755589f55ad79931cf32b57871976ffb1922751fee749697565515f"),
        ("186048", "c6da02944aa6bc963a7223582deffaa4b4c2c4051845b95ff9ec5a13b0f8fafc"),
    ];

    private static SelftestExecutionRowResult ShapeRow(DeclaredSelftestRow row)
    {
        if (row.IsExact)
        {
            SelftestContentIdentity identity = SelftestContentIdentity.Exact(
                row.FixtureId,
                EducationalSelftestExecutionTestData.Read(row.ExpectedSha256)
            );
            return new(row.FixtureId, true, new([]))
            {
                ExpectedIdentities = new([identity]),
                ObservedIdentities = new([identity]),
            };
        }
        bool graph = row.Purpose == "graph_case1a_forward_backward";
        (string ByteCount, string Sha256)[] packs = graph ? Float32GraphExpectedPacks : Float32OptimizerExpectedPacks;
        SelftestContentIdentity[] identities =
        [
            .. packs.Select(pack => new SelftestContentIdentity(
                "shape_pack",
                TensorPackContractId,
                TensorPackMediaType,
                pack.ByteCount,
                pack.Sha256
            )),
        ];
        ToleranceComparisonResult[] results =
        [
            .. Enumerable
                .Range(0, graph ? 2 : 8)
                .Select(_ =>
                    (ToleranceComparisonResult)
                        new ComparisonNoEvidence("unresolved_elementary_function_envelope", new(["shape_control"]))
                ),
        ];
        return new(row.FixtureId, null, new(results))
        {
            ExpectedIdentities = new(identities),
            ObservedIdentities = new(identities),
        };
    }
}
