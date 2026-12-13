using System;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>
/// One engine's routes and executions, and the shared run over an authenticated declaration that calls them.
/// </summary>
internal sealed class SelftestEngineBindings(
    Action<ExecutionConfiguration> validateRoute,
    SelftestCommonCalls common,
    SelftestNumericalCalls numerical
)
{
    internal Action<ExecutionConfiguration> ValidateRoute { get; } = validateRoute;
    internal SelftestCommonCalls CommonCalls { get; } = common;
    internal SelftestNumericalCalls NumericalCalls { get; } = numerical;

    /// <summary>Runs one common row through this engine's executions.</summary>
    internal SelftestExecutionRowResult ExecuteCommonRow(
        DeclaredSelftestRow row,
        ExecutionConfiguration route,
        Func<string, byte[]> read,
        Action? numericalStarted = null
    )
    {
        return SelftestCommonRows.Execute(row, route, read, numericalStarted, CommonCalls);
    }

    internal SelftestExecutionResult Execute(
        DeclaredSelftestRoster roster,
        Func<string, byte[]> read,
        Func<ExecutionConfiguration, ComparisonSequence<ElementaryRouteBinding>> bindings,
        ElementaryEnvelopeCatalog catalog
    )
    {
        return ExecuteRows(roster, read, bindings, catalog, null, null);
    }

    internal SelftestExecutionResult ExecuteSelected(
        DeclaredSelftestRoster roster,
        ExecutionConfiguration selected,
        Func<string, byte[]> read,
        Func<ExecutionConfiguration, ComparisonSequence<ElementaryRouteBinding>> bindings,
        ElementaryEnvelopeCatalog catalog,
        Action? numericalStarted = null
    )
    {
        if (!roster.AdmittedRoutes.Contains(selected))
        {
            throw new ArgumentException("Selected selftest route must occur in the complete authenticated roster.");
        }

        return ExecuteRows(roster, read, bindings, catalog, selected, numericalStarted);
    }

    private SelftestExecutionResult ExecuteRows(
        DeclaredSelftestRoster roster,
        Func<string, byte[]> readObject,
        Func<ExecutionConfiguration, ComparisonSequence<ElementaryRouteBinding>> bindings,
        ElementaryEnvelopeCatalog catalog,
        ExecutionConfiguration? selected,
        Action? numericalStarted
    )
    {
        SelftestRowCallbacks callbacks = new(
            ValidateRoute,
            (row, route, read) => ExecuteCommonRow(row, route, read, numericalStarted),
            (row, route, read) =>
                SelftestNumericalRows.Execute(
                    row,
                    route,
                    read,
                    bindings(route),
                    catalog,
                    numericalStarted,
                    NumericalCalls
                )
        );
        return SelftestRowDriver.Execute(roster, readObject, callbacks, selected);
    }
}
