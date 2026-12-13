using System;
using System.Linq;
using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Optimized.Tests.Diagnostic;

/// <summary>
/// Verifies Kamerton.Optimized against the shared HashSet-based DiagnosticResetPlanOperation,
/// including acceptance of unsorted per-neuron inspection metrics and refusal of invalid selections.
/// </summary>
public sealed class DiagnosticResetPlanTests
{
    /// <summary>
    /// Shared HashSet indexing accepts unsorted per-neuron inspection metrics while canonicalizing output order.
    /// </summary>
    [Fact]
    public void ShouldReturnCanonicallySortedSelectionsWhenInspectionMetricsAreUnsorted()
    {
        // Given: an authentic inspection whose per-neuron metrics are placed in descending (unsorted) order.
        DiagnosticInspection authentic = EngineDiagnosticsFacadeTestContext.Inspection(
            EngineDiagnosticsFacadeTestContext.Admit(EngineDiagnosticsFacadeTestContext.Configuration())
        );
        DiagnosticMetric[] reversedMetrics = [.. authentic.Metrics.Reverse()];
        DiagnosticInspection unsortedInspection = new(
            authentic.RegistryVersion,
            authentic.ConfigurationSha256,
            authentic.SnapshotIdentitySha256,
            authentic.InspectionIdentitySha256,
            reversedMetrics
        );
        FixedDiagnosticPolicy policy = new([new NeuronCoordinate(0, 2), new NeuronCoordinate(0, 0)]);

        // When: propose_reset_plan validates caller selections against the unsorted inspection.
        DiagnosticResetPlan plan = DiagnosticResetPlanOperation.ProposeResetPlan(
            new DiagnosticResetPlanRequest(unsortedInspection, policy)
        );

        // Then: unsorted per-neuron metrics are accepted and selections are returned in ascending canonical order.
        Assert.True(plan.AdvisoryOnly);
        Assert.Equal(unsortedInspection.InspectionIdentitySha256, plan.InspectionIdentitySha256);
        Assert.Equal([new NeuronCoordinate(0, 0), new NeuronCoordinate(0, 2)], plan.Selections);
    }

    /// <summary>Shared reset-plan validation still refuses duplicate or uninspected coordinates.</summary>
    [Fact]
    public void ShouldRejectResetPlanWhenSelectionsAreDuplicateOrUninspected()
    {
        // Given: an authentic inspection with three inspected neurons (0, 1, 2) in block 0.
        DiagnosticInspection inspection = EngineDiagnosticsFacadeTestContext.Inspection(
            EngineDiagnosticsFacadeTestContext.Admit(EngineDiagnosticsFacadeTestContext.Configuration())
        );

        // When: duplicate selections and uninspected coordinates are each proposed against the inspection.
        DiagnosticException duplicateError = Assert.Throws<DiagnosticException>(() =>
            DiagnosticResetPlanOperation.ProposeResetPlan(
                new DiagnosticResetPlanRequest(
                    inspection,
                    new FixedDiagnosticPolicy([new NeuronCoordinate(0, 1), new NeuronCoordinate(0, 1)])
                )
            )
        );
        DiagnosticException uninspectedError = Assert.Throws<DiagnosticException>(() =>
            DiagnosticResetPlanOperation.ProposeResetPlan(
                new DiagnosticResetPlanRequest(inspection, new FixedDiagnosticPolicy([new NeuronCoordinate(0, 99)]))
            )
        );

        // Then: both invalid selections fail closed with the shared unique-inspected-coordinates diagnostic.
        Assert.Contains("unique inspected neuron coordinates", duplicateError.Message, StringComparison.Ordinal);
        Assert.Contains("unique inspected neuron coordinates", uninspectedError.Message, StringComparison.Ordinal);
    }
}
