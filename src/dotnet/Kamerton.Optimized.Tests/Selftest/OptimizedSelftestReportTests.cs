using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using static Kamerton.Optimized.Tests.Selftest.OptimizedSelftestExecutionTestData;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>Report binding for one exact selected route and refusal of caller configuration.</summary>
public sealed class OptimizedSelftestReportTests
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
        DeclaredSelftestRoster roster = Roster();
        ExecutionConfiguration route =
            mode == "fp32" ? ExecutionConfigurations.Float32Route : ExecutionConfigurations.BFloat16Route;
        EngineRequest request = SelftestRequest(route);
        List<ExecutionConfiguration> visited = [];
        ComparisonSequence<ElementaryRouteBinding> Bind(ExecutionConfiguration actual)
        {
            visited.Add(actual);
            return new([]);
        }

        // When: the prepared engine operation executes only the applicable six rows and serializes the inline report.
        EngineReport report = OptimizedSelftestOperation.ExecutePrepared(
            request,
            ProtocolJson.CanonicalSha256(JsonSerializer.SerializeToUtf8Bytes(request)),
            roster,
            Read,
            Bind,
            Catalog()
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

    /// <summary>A nonempty configuration cannot trigger retained fixture execution.</summary>
    [Fact]
    public void ShouldRejectCallerConfigurationWhenPreparedSelftestRequiresEmptyRequest()
    {
        // Given: caller-selected configuration contrary to the selftest request contract.
        ExecutionConfiguration route = ExecutionConfigurations.Float32Route;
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
            _ = OptimizedSelftestOperation.ExecutePrepared(
                request,
                new string('a', 64),
                Roster(),
                RefuseFetch,
                _ => new([]),
                Catalog()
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
