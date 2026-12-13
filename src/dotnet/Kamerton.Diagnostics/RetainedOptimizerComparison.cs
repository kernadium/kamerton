using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics;

/// <summary>
/// Joins actual reconstructed optimizer captures to the complete retained apply asset under operative TOL-001.
/// </summary>
internal static class RetainedOptimizerComparison
{
    internal static ToleranceComparisonResult Compare(
        RetainedSelftestCase fixture,
        OptimizerSelftestObservation observed,
        OptimizerSelftestObservation golden,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog
    )
    {
        if (
            fixture.CaseId is not ("adamw32_four_apply_v1" or "hybrid_q8_four_apply_v1")
            || fixture.NumericMode is not ("fp32" or "bf16")
        )
        {
            throw new JsonException("Retained optimizer comparison requires its exact declared case and numeric mode.");
        }
        if (observed.ApplyIndex is < 1 or > 4 || golden.ApplyIndex != observed.ApplyIndex)
        {
            throw new ArgumentException("Actual and expected optimizer captures must select the same retained apply.");
        }
        string role =
            "apply" + observed.ApplyIndex.ToString("D2", CultureInfo.InvariantCulture) + "_optimizer_tolerance";
        RetainedTolerancePlan plan = RetainedTolerancePlan.Optimizer(
            fixture.ReadArtifact(role, "kamerton:tolerance:1.0", "application/json")
        );
        if (golden.UpdateCount != plan.ExactUpdateCount)
        {
            throw new JsonException("Retained expected optimizer capture contradicts its exact asset update count.");
        }
        Dictionary<string, ComparisonTensor> expected = ComparisonTensorPacks.Read(golden.NumericalState, static name =>
            name
        );
        Dictionary<string, ComparisonTensor> candidate = ComparisonTensorPacks.Read(
            observed.NumericalState,
            static name => name
        );
        return plan.Compare(expected, candidate, bindings, catalog, observed.UpdateCount);
    }
}
