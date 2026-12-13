using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>Joins the actual graph pack to the complete declared retained phase sites and their TOL-001 rows.</summary>
internal static class RetainedGraphComparison
{
    private static readonly string[] ForwardSites =
    [
        "blocks.00000000.next_residual_stream",
        "blocks.00000001.next_residual_stream",
        "prediction",
    ];

    internal static ToleranceComparisonResult Compare(
        RetainedSelftestCase fixture,
        SnapshotArtifactSource observed,
        bool forward,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog
    )
    {
        ComparisonSequence<string> sites = Sites(fixture, forward);
        string phase = forward ? "canonical_forward_v1" : "canonical_backward_v1";
        string role = forward ? "phase01_forward_tolerance" : "phase01_backward_tolerance";
        RetainedTolerancePlan plan = RetainedTolerancePlan.Graph(
            fixture.ReadArtifact(role, "kamerton:tolerance:1.0", "application/json"),
            phase,
            fixture.NumericMode,
            sites
        );
        RetainedSelftestArtifact expected = fixture.ReadTensorPack(
            forward ? "phase01_expected_forward" : "phase01_expected_backward"
        );
        string Name(string name)
        {
            return SelftestGraphRecordNames.Comparison(name, forward);
        }
        Dictionary<string, ComparisonTensor> golden = ComparisonTensorPacks.Read(expected, Name);
        Dictionary<string, ComparisonTensor> candidate = ComparisonTensorPacks.Read(observed, Name);
        return plan.Compare(golden, candidate, bindings, catalog);
    }

    internal static ComparisonSequence<string> Sites(RetainedSelftestCase fixture, bool forward)
    {
        if (fixture.CaseId != "case1_benign_graph_v1" || fixture.VariantId != "benign_mse_output_bias")
        {
            throw new JsonException("Selected selftest graph comparison requires the exact retained case1a variant.");
        }
        if (
            !ForwardSites.All(site => fixture.ComparisonSites.Contains(site, StringComparer.Ordinal))
            || !fixture.ComparisonSites.Contains("loss", StringComparer.Ordinal)
            || !fixture.ComparisonSites.Contains("input_gradient", StringComparer.Ordinal)
        )
        {
            throw new JsonException("Retained case1a comparison inventory lacks a required phase site.");
        }
        IEnumerable<string> selected = forward
            ? ForwardSites
            : fixture.ComparisonSites.Where(site => !ForwardSites.Contains(site, StringComparer.Ordinal));
        HashSet<string> observableIds = new(
            selected.Select(name => SelftestGraphRecordNames.Comparison(name, forward)),
            StringComparer.Ordinal
        );
        string role = forward ? "phase01_forward_tolerance" : "phase01_backward_tolerance";
        using JsonDocument asset = RetainedTolerancePlan.Open(
            fixture.ReadArtifact(role, "kamerton:tolerance:1.0", "application/json"),
            "graph_phase_tolerance_v1"
        );
        // Retained asset order is the comparator's forward/reverse-topological phase order.
        ComparisonSequence<string> names = new(
            asset
                .RootElement.GetProperty("payload")
                .GetProperty("comparisons")
                .EnumerateArray()
                .Select(row => SelftestComparisonRecords.Text(row.GetProperty("comparison_id")))
                .Where(observableIds.Contains)
        );
        return names.Count == (forward ? 3 : 14)
            ? names
            : throw new JsonException(
                "Selected retained graph selftest must cover all three forward and fourteen backward sites."
            );
    }
}
