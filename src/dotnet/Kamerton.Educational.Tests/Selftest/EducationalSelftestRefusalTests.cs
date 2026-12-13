using System;
using System.Linq;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using ComparisonNoEvidence = Kamerton.Diagnostics.ToleranceComparisonResult.ComparisonNoEvidence;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>Refusals of foreign routes, contradictory comparison joins and aggregate passes without evidence.</summary>
public sealed class EducationalSelftestRefusalTests
{
    /// <summary>Reference representation authentication does not authorize a foreign engine implementation.</summary>
    [Fact]
    public void ShouldRejectForeignRouteWhenDeclaredReferenceIsNotEducational()
    {
        // Given: a closed reference declaration whose route contradicts this engine's identity.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster([
            EducationalExecution.Float32Route with
            {
                EngineId = "dotnet_optimized",
            },
        ]);
        byte[] Read(string digest)
        {
            throw new InvalidOperationException("No execution input may be fetched for a foreign route.");
        }

        // When: the private execution boundary resolves every declared route before work begins.
        void Execute()
        {
            _ = EducationalSelftestExecution.Engine.Execute(
                roster,
                Read,
                _ => new([]),
                EducationalSelftestExecutionTestData.Catalog()
            );
        }

        // Then: ordinary dotnet_educational identity admission refuses rather than treating a reference as an
        // executable capability.
        Assert.Throws<ArgumentException>(Execute);
    }

    /// <summary>
    /// Source artifacts and complete graph sites cannot be silently replaced by a valid unrelated reference.
    /// </summary>
    /// <param name="mutation">The exact contradictory declared comparison reference.</param>
    [Theory]
    [InlineData("expected-pack", Label = "expected-pack")]
    [InlineData("tolerance-asset", Label = "tolerance-asset")]
    [InlineData("missing-site", Label = "missing-site")]
    [InlineData("reordered-site", Label = "reordered-retained-phase-sites")]
    public void ShouldRejectComparisonJoinWhenDeclaredGraphReferenceContradictsSource(string mutation)
    {
        // Given: an authenticated reference roster with a well-formed but contradictory graph declaration.
        DeclaredSelftestRoster original = EducationalSelftestExecutionTestData.Roster();
        JsonArray rows = JsonNode.Parse(original.Rows.GetRawText())!.AsArray();
        JsonArray entries = rows.OfType<JsonObject>()
            .First(row => row["purpose"]!.GetValue<string>() == "graph_case1a_forward_backward")["comparison"]![
            "comparisons"
        ]!.AsArray();
        Substitute(entries, mutation);
        byte[] bytes = ProtocolJson.Canonicalize(Encoding.UTF8.GetBytes(rows.ToJsonString()));
        DeclaredSelftestRoster changed = DeclaredSelftestRoster.Authenticate(
            bytes,
            original.AdmittedRoutes,
            EducationalSelftestExecutionTestData.Read
        );

        // When: execution joins the declared graph phases to the source case actually being executed.
        void Execute()
        {
            _ = EducationalSelftestExecution.Engine.Execute(
                changed,
                EducationalSelftestExecutionTestData.Read,
                _ => new([]),
                EducationalSelftestExecutionTestData.Catalog()
            );
        }

        // Then: no actual computation or missing-envelope result can hide a contradictory identity or omitted site.
        JsonException error = Assert.Throws<JsonException>(Execute);
        string expectedMessage = mutation is "missing-site" or "reordered-site"
            ? "exact ordered retained phase comparison sites"
            : "declared comparison identity";
        Assert.Contains(expectedMessage, error.Message, StringComparison.Ordinal);
    }

    private static void Substitute(JsonArray entries, string mutation)
    {
        if (mutation == "reordered-site")
        {
            JsonNode first = entries[0]!.DeepClone();
            entries[0] = entries[1]!.DeepClone();
            entries[1] = first;
            return;
        }
        if (mutation == "missing-site")
        {
            entries.RemoveAt(0);
            return;
        }
        string property = mutation == "expected-pack" ? "expected_pack_identity" : "tolerance_asset_identity";
        JsonObject other = entries
            .OfType<JsonObject>()
            .First(entry => entry["phase"]!.GetValue<string>() == "canonical_backward_v1");
        entries[0]![property] = other[property]!.DeepClone();
    }

    /// <summary>Aggregation cannot rescue a failing row or give an empty numerical result a success verdict.</summary>
    /// <param name="variant">The exact result variant lacking a complete passing comparison.</param>
    [Theory]
    [InlineData("exact-mismatch", Label = "exact-mismatch")]
    [InlineData("no-evidence", Label = "no-evidence")]
    [InlineData("empty-numerical", Label = "empty-numerical")]
    [InlineData("empty-verdict", Label = "empty-verdict")]
    public void ShouldPreventAggregatePassWhenOneRowHasNoPassingEvidence(string variant)
    {
        // Given: one genuinely passing exact row alongside a selected failing or unavailable row.
        SelftestExecutionRowResult failed = variant switch
        {
            "exact-mismatch" => new("selected", false, new([])),
            "no-evidence" => new(
                "selected",
                null,
                new([new ComparisonNoEvidence("unresolved_elementary_function_envelope", new([]))])
            ),
            "empty-numerical" => new("selected", null, new([])),
            _ => new("selected", null, new([new ToleranceComparisonVerdict(new([]), new([]))])),
        };

        // When: the same private aggregate used by complete native execution joins both rows.
        SelftestExecutionResult aggregate = new(new([new("passing", true, new([])), failed]));

        // Then: another passing row cannot erase the absent or failed independent comparison.
        Assert.False(failed.Passed);
        Assert.False(aggregate.Passed);
        Assert.False(new SelftestExecutionResult(new([])).Passed);
    }
}
