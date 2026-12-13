using System;
using System.Collections.Generic;
using System.Globalization;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.SnapshotArtifacts;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>
/// Engine-owned executions of one retained numerical selftest case; the row joins, comparisons and
/// captures around them are family-shared.
/// </summary>
internal sealed class SelftestNumericalCalls(
    Func<
        RetainedSelftestCase,
        ExecutionConfiguration,
        Action?,
        (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward)
    > executeGraph,
    Func<RetainedSelftestCase, ExecutionConfiguration, uint, Action?, OptimizerSelftestObservation> executeOptimizer,
    Func<RetainedSelftestCase, ExecutionConfiguration, uint, OptimizerSelftestObservation> readOptimizerGolden
)
{
    internal Func<
        RetainedSelftestCase,
        ExecutionConfiguration,
        Action?,
        (SnapshotArtifactSource Forward, SnapshotArtifactSource Backward)
    > ExecuteGraph { get; } = executeGraph;
    internal Func<
        RetainedSelftestCase,
        ExecutionConfiguration,
        uint,
        Action?,
        OptimizerSelftestObservation
    > ExecuteOptimizer { get; } = executeOptimizer;
    internal Func<
        RetainedSelftestCase,
        ExecutionConfiguration,
        uint,
        OptimizerSelftestObservation
    > ReadOptimizerGolden { get; } = readOptimizerGolden;
}

/// <summary>Joins one numerical selftest row to its retained cases and compares the engine's observations.</summary>
internal static class SelftestNumericalRows
{
    internal static SelftestNumericalExecutionResult Execute(
        DeclaredSelftestRow row,
        ExecutionConfiguration route,
        Func<string, byte[]> read,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog,
        Action? numericalStarted,
        SelftestNumericalCalls calls
    )
    {
        JsonElement wrapper = SelftestComparisonBindings.ReadInput(row.InputSha256, route, read);
        string purpose = wrapper.GetProperty("fixture_id").GetString()!;
        if (row.Purpose != purpose)
        {
            throw new JsonException("Numerical input purpose differs from its admitted row.");
        }
        JsonElement sources = wrapper.GetProperty("source_case_manifests");
        JsonElement comparison = row.Comparison;
        return purpose switch
        {
            "graph_case1a_forward_backward" => ExecuteGraph(
                sources,
                comparison,
                route,
                read,
                bindings,
                catalog,
                numericalStarted,
                calls
            ),
            "optimizer_apply_kat" => ExecuteOptimizer(
                sources,
                comparison,
                route,
                read,
                bindings,
                catalog,
                numericalStarted,
                calls
            ),
            _ => throw new JsonException("Unsupported numerical selftest row."),
        };
    }

    private static SelftestNumericalExecutionResult ExecuteGraph(
        JsonElement sources,
        JsonElement comparison,
        ExecutionConfiguration route,
        Func<string, byte[]> read,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog,
        Action? numericalStarted,
        SelftestNumericalCalls calls
    )
    {
        if (sources.GetArrayLength() != 1)
        {
            throw new JsonException("Graph selftest requires exactly its retained source case.");
        }
        RetainedSelftestCase fixture = SelftestComparisonBindings.ReadCase(sources[0], read);
        SelftestComparisonBindings.BindGraph(comparison, fixture);
        (SnapshotArtifactSource forward, SnapshotArtifactSource backward) = calls.ExecuteGraph(
            fixture,
            route,
            numericalStarted
        );
        using (forward)
        using (backward)
        {
            return SelftestComparisonBindings.CaptureGraph(
                fixture,
                forward,
                backward,
                new([
                    RetainedGraphComparison.Compare(fixture, forward, true, bindings, catalog),
                    RetainedGraphComparison.Compare(fixture, backward, false, bindings, catalog),
                ])
            );
        }
    }

    private static SelftestNumericalExecutionResult ExecuteOptimizer(
        JsonElement sources,
        JsonElement comparison,
        ExecutionConfiguration route,
        Func<string, byte[]> read,
        ComparisonSequence<ElementaryRouteBinding> bindings,
        ElementaryEnvelopeCatalog catalog,
        Action? numericalStarted,
        SelftestNumericalCalls calls
    )
    {
        JsonElement variants = comparison.GetProperty("variants");
        if (sources.GetArrayLength() != variants.GetArrayLength())
        {
            throw new JsonException("Optimizer selftest sources must join every declared variant.");
        }
        List<ToleranceComparisonResult> results = [];
        List<SelftestContentIdentity> expectedIdentities = [];
        List<SelftestContentIdentity> observedIdentities = [];
        for (int variant = 0; variant < variants.GetArrayLength(); variant++)
        {
            if (sources[variant].GetRawText() != variants[variant].GetProperty("source_case_manifest").GetRawText())
            {
                throw new JsonException("Optimizer execution must join its declared variant source.");
            }
            RetainedSelftestCase fixture = SelftestComparisonBindings.ReadCase(sources[variant], read);
            string expectedVariant = fixture.CaseId switch
            {
                "adamw32_four_apply_v1" => "adamw32",
                "hybrid_q8_four_apply_v1" => "hybrid_blockwise_adamw8bit",
                _ => throw new JsonException("Unsupported retained optimizer selftest case."),
            };
            SelftestComparisonRecords.RequireText(variants[variant].GetProperty("optimizer_variant"), expectedVariant);
            foreach (JsonElement step in variants[variant].GetProperty("steps").EnumerateArray())
            {
                uint index = uint.Parse(step.GetProperty("apply_index").GetString()!, CultureInfo.InvariantCulture);
                SelftestComparisonBindings.BindOptimizer(step, fixture, index);
                // These KAT inputs declare independent retained starts, not sequential golden injection.
                using OptimizerSelftestObservation observed = calls.ExecuteOptimizer(
                    fixture,
                    route,
                    index,
                    numericalStarted
                );
                using OptimizerSelftestObservation expected = calls.ReadOptimizerGolden(fixture, route, index);
                results.Add(RetainedOptimizerComparison.Compare(fixture, observed, expected, bindings, catalog));
                (SelftestContentIdentity[] retained, SelftestContentIdentity[] actual) =
                    SelftestComparisonBindings.CaptureOptimizer(fixture, index, observed);
                expectedIdentities.AddRange(retained);
                observedIdentities.AddRange(actual);
            }
        }
        return new(new(results), new(expectedIdentities), new(observedIdentities));
    }
}
