using System;
using System.Linq;
using System.Text.Json;
using System.Text.Json.Nodes;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Optimizer;
using Kamerton.Educational.Tests.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Selftest;
using Xunit;
using ToleranceComparisonVerdict = Kamerton.Diagnostics.ToleranceComparisonResult.ToleranceComparisonVerdict;

namespace Kamerton.Educational.Tests.Optimizer.Selftest;

public sealed partial class OptimizerSelftestExecutionTests
{
    /// <summary>Exact-law disagreement remains a failure while numerical route bounds are unresolved.</summary>
    [Fact]
    public void ShouldFailExactCountWhenElementaryBoundsAreUnavailable()
    {
        // Given: actual retained state and one contradictory exact update count.
        RetainedSelftestCase fixture = OptimizerSelftestFixture.ReadCase(false, false);
        using OptimizerSelftestObservation golden = OptimizerSelftestExecution.ReadGolden(
            fixture,
            EducationalExecution.Float32Route,
            1
        );
        OptimizerSelftestObservation observed = golden with { UpdateCount = 2 };
        // When: the retained comparator has no admitted engine-specific elementary bindings.
        ToleranceComparisonResult result = RetainedOptimizerComparison.Compare(
            fixture,
            observed,
            golden,
            new([]),
            OptimizerSelftestFixture.ReadEnvelopeCatalog()
        );
        // Then: exact disagreement is retained as failed, not hidden inside no_evidence.
        ToleranceComparisonVerdict verdict = Assert.IsType<ToleranceComparisonVerdict>(result);
        Assert.Equal("fail", verdict.Status);
        Assert.Equal(["exact_update_count"], verdict.ExactFailureReasonIds);
    }

    /// <summary>Declared group order and comparison order are binding even when all identities authenticate.</summary>
    /// <param name="mutation">One independent ordered-site substitution.</param>
    [Theory]
    [InlineData("group-order", Label = "optimizer-group-order")]
    [InlineData("site-order", Label = "optimizer-site-order")]
    [InlineData("site-id", Label = "optimizer-undeclared-site")]
    public void ShouldRejectDeclaredOptimizerSitesWhenExecutionOrderDiffers(string mutation)
    {
        // Given: an authenticated step from the actual shipped roster and retained source.
        DeclaredSelftestRoster roster = EducationalSelftestExecutionTestData.Roster();
        JsonElement row = roster
            .Rows.EnumerateArray()
            .First(item =>
                item.GetProperty("purpose").GetString() == "optimizer_apply_kat"
                && item.GetProperty("comparison").GetProperty("admitted_route").GetProperty("compute_dtype").GetString()
                    == "fp32"
            );
        JsonObject step = JsonNode
            .Parse(row.GetProperty("comparison").GetProperty("variants")[0].GetProperty("steps")[0].GetRawText())!
            .AsObject();
        JsonArray groups = step["groups"]!.AsArray();
        JsonArray selected = mutation == "group-order" ? groups : groups[0]!["comparisons"]!.AsArray();
        if (mutation == "site-id")
        {
            selected[0]!["comparison_id"] = "undeclared.master_parameter";
        }
        else
        {
            JsonNode first = selected[0]!.DeepClone();
            selected[0] = selected[1]!.DeepClone();
            selected[1] = first;
        }
        using JsonDocument document = JsonDocument.Parse(step.ToJsonString());
        // When: execution binds the declared step to the retained asset without sorting.
        JsonException error = Assert.Throws<JsonException>(() =>
            SelftestComparisonBindings.BindOptimizer(
                document.RootElement,
                OptimizerSelftestFixture.ReadCase(false, false),
                1
            )
        );
        // Then: missing or reordered executed sites cannot inherit an admitted numerical row.
        Assert.Contains("retained asset order", error.Message, StringComparison.Ordinal);
    }
}
