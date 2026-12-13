using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Graph;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>
/// Report binding for one exact selected route and refusal of substituted evidence or caller configuration.
/// </summary>
public sealed class EducationalSelftestReportTests
{
    private static readonly string[] SelectedCommonOutputNames =
    [
        "scalar_conversion",
        "normal_random_numbers",
        "random_permutation",
        "initial_parameters",
    ];

    /// <summary>Claims only the requested route, with real payload identities and honest missing evidence.</summary>
    /// <param name="mode">The exact registered dtype under test.</param>
    [Theory]
    [InlineData("fp32", Label = "selected-fp32")]
    [InlineData("bf16", Label = "selected-bf16")]
    public void ShouldBindSixRowsWhenOneExactRouteIsRequested(string mode)
    {
        // Given: a complete two-route roster but one exact selftest request and no elementary envelopes.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        ExecutionConfiguration route =
            mode == "fp32" ? EducationalExecution.Float32Route : EducationalExecution.BFloat16Route;
        EngineRequest request = SelftestRequest(route);
        List<ExecutionConfiguration> visited = [];
        ComparisonSequence<ElementaryRouteBinding> Bind(ExecutionConfiguration actual)
        {
            visited.Add(actual);
            return new([]);
        }

        // When: the prepared engine operation executes only the applicable six rows and serializes the inline report.
        EngineReport report = EducationalSelftestOperation.ExecutePrepared(
            request,
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(request)),
            roster,
            EducationalSelftestExecutionTestData.Read,
            Bind,
            EducationalSelftestExecutionTestData.Catalog()
        );
        using JsonDocument serialized = JsonDocument.Parse(ProtocolJson.SerializeReport(report));
        JsonElement selftest = serialized.RootElement.GetProperty("provenance").GetProperty("selftest");
        JsonElement rows = selftest.GetProperty("results");

        // Then: full-roster identity survives, ordinary artifacts are absent and NoEvidence cannot pass.
        Assert.Equal(roster.Sha256, selftest.GetProperty("fixture_roster_sha256").GetString());
        Assert.Equal(6, rows.GetArrayLength());
        Assert.Equal(ProtocolConstants.FailedExitCode, report.ExitCode);
        Assert.Equal(ProtocolConstants.FailedStatus, report.Status);
        Assert.Equal("selftest_failed", report.Error!.ReasonCode);
        Assert.Empty(report.Outputs);
        Assert.All(visited, actual => Assert.Equal(route, actual));
        Assert.Equal(2, visited.Count);
        foreach (JsonElement row in rows.EnumerateArray())
        {
            JsonElement expected = row.GetProperty("expected_identity");
            JsonElement observed = row.GetProperty("observed_identity");
            bool exact = row.GetProperty("comparison_kind").GetString() == "exact_bytes";
            if (exact)
            {
                Assert.Equal(JsonValueKind.Object, expected.ValueKind);
                Assert.Equal(5, expected.EnumerateObject().Count());
                Assert.Equal(expected.GetRawText(), observed.GetRawText());
                Assert.Contains(expected.GetProperty("name").GetString(), SelectedCommonOutputNames);
                Assert.Equal("passed", row.GetProperty("verdict").GetString());
            }
            else
            {
                Assert.Equal(JsonValueKind.Array, expected.ValueKind);
                int count = row.GetProperty("fixture_id").GetString()!.StartsWith("graph_", StringComparison.Ordinal)
                    ? 2
                    : 16;
                Assert.Equal(count, expected.GetArrayLength());
                Assert.Equal(count, observed.GetArrayLength());
                Assert.All(observed.EnumerateArray(), identity => Assert.Equal(5, identity.EnumerateObject().Count()));
                Assert.Equal("no_evidence", row.GetProperty("verdict").GetString());
                Assert.All(row.GetProperty("comparison_evidence").GetProperty("results").EnumerateArray(), result =>
                    Assert.Equal("no_evidence", result.GetProperty("status").GetString())
                );
            }
        }
    }

    private static readonly Lazy<SelftestExecutionResult> CapturedReportExecution = new(() =>
        EducationalSelftestExecution.Engine.ExecuteSelected(
            EducationalSelftestExecutionTestData.Roster(),
            EducationalExecution.Float32Route,
            EducationalSelftestExecutionTestData.Read,
            _ => new([]),
            EducationalSelftestExecutionTestData.Catalog()
        )
    );

    /// <summary>
    /// Partial execution and invented identities are rejected rather than projected as complete claims.
    /// </summary>
    /// <param name="mutation">One independent result-collection defect.</param>
    [Theory]
    [InlineData("truncated", Label = "truncated-actual-row-closure")]
    [InlineData("fixture", Label = "foreign-actual-row-id")]
    [InlineData("missing", Label = "missing-actual-payload")]
    [InlineData("contract", Label = "input-contract-as-output-role")]
    public void ShouldRejectIncompleteReportWhenExecutionEvidenceIsSubstituted(string mutation)
    {
        // Given: one immutable actual selected-route capture followed by an independently addressed mutation.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        ExecutionConfiguration route = EducationalExecution.Float32Route;
        SelftestExecutionResult result = CapturedReportExecution.Value;
        SelftestExecutionRowResult exact = result.Rows[0];
        SelftestExecutionResult changed = mutation switch
        {
            "truncated" => new(new(result.Rows.Take(5))),
            "fixture" => new(
                new(result.Rows.Select((row, index) => index == 0 ? row with { FixtureId = "invented" } : row))
            ),
            "missing" => new(
                new(result.Rows.Select((row, index) => index == 0 ? row with { ExpectedIdentities = new([]) } : row))
            ),
            "contract" => new(
                new(
                    result.Rows.Select(
                        (row, index) =>
                            index == 0
                                ? row with
                                {
                                    ExpectedIdentities = new([
                                        exact.ExpectedIdentities[0] with
                                        {
                                            ContractId = "kamerton:scalar_conversion_kat:1.0",
                                        },
                                    ]),
                                    ObservedIdentities = new([
                                        exact.ObservedIdentities[0] with
                                        {
                                            ContractId = "kamerton:scalar_conversion_kat:1.0",
                                        },
                                    ]),
                                }
                                : row
                    )
                )
            ),
            _ => throw new ArgumentException("Unknown report evidence mutation."),
        };

        // When: this one malformed collection reaches the shared prepared report admission boundary.
        void Bind()
        {
            _ = SelftestReportBinding.Create(
                SelftestRequest(route),
                new string('a', 64),
                route,
                roster,
                changed,
                GraphOperationReport.Provenance()
            );
        }

        // Then: this defect cannot become a completed report.
        Assert.Throws<JsonException>(Bind);
    }

    /// <summary>A nonempty configuration cannot trigger retained fixture execution.</summary>
    [Fact]
    public void ShouldRejectCallerConfigurationWhenPreparedSelftestRequiresEmptyRequest()
    {
        // Given: caller-selected configuration contrary to the selftest request contract.
        ExecutionConfiguration route = EducationalExecution.Float32Route;
        EngineRequest request = new(
            ProtocolConstants.ContractId,
            "bad-selftest",
            "selftest",
            "output",
            route,
            false,
            JsonSerializer.SerializeToElement(new { fixture = "caller-selected" }),
            [],
            []
        );
        byte[] RefuseFetch(string digest)
        {
            throw new InvalidOperationException("Invalid requests must be rejected before reading execution inputs.");
        }

        // When: the prepared engine operation receives the invalid request.
        void Execute()
        {
            _ = EducationalSelftestOperation.ExecutePrepared(
                request,
                new string('a', 64),
                EducationalSelftestExecutionTestData.Roster(),
                RefuseFetch,
                _ => new([]),
                EducationalSelftestExecutionTestData.Catalog()
            );
        }

        // Then: admission rejects instead of reporting a partial selftest success.
        Assert.Throws<ArgumentException>(Execute);
    }

    private static EngineRequest SelftestRequest(ExecutionConfiguration route)
    {
        return new(
            ProtocolConstants.ContractId,
            "prepared-selftest",
            "selftest",
            "output",
            route,
            false,
            JsonSerializer.SerializeToElement(new { }),
            [],
            []
        );
    }
}
