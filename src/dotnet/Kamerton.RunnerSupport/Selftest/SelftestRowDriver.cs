using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.RunnerSupport.Selftest;

/// <summary>Engine-owned capability decisions and executions for one family-shared row loop.</summary>
internal sealed class SelftestRowCallbacks(
    Action<ExecutionConfiguration> validateRoute,
    Func<DeclaredSelftestRow, ExecutionConfiguration, Func<string, byte[]>, SelftestExecutionRowResult> executeExact,
    Func<
        DeclaredSelftestRow,
        ExecutionConfiguration,
        Func<string, byte[]>,
        SelftestNumericalExecutionResult
    > executeNumerical
)
{
    internal Action<ExecutionConfiguration> ValidateRoute { get; } = validateRoute;
    internal Func<
        DeclaredSelftestRow,
        ExecutionConfiguration,
        Func<string, byte[]>,
        SelftestExecutionRowResult
    > ExecuteExact { get; } = executeExact;
    internal Func<
        DeclaredSelftestRow,
        ExecutionConfiguration,
        Func<string, byte[]>,
        SelftestNumericalExecutionResult
    > ExecuteNumerical { get; } = executeNumerical;
}

/// <summary>
/// Ordered selftest row/input mechanics; engine calls, mathematics and capabilities stay in callbacks.
/// </summary>
internal static class SelftestRowDriver
{
    internal static SelftestExecutionResult Execute(
        DeclaredSelftestRoster roster,
        Func<string, byte[]> readObject,
        SelftestRowCallbacks callbacks,
        ExecutionConfiguration? selected
    )
    {
        ArgumentNullException.ThrowIfNull(roster);
        foreach (ExecutionConfiguration route in roster.AdmittedRoutes)
        {
            callbacks.ValidateRoute(route);
        }
        Dictionary<string, byte[]> authenticated = [with(StringComparer.Ordinal)];
        byte[] ReadVerifiedObject(string digest)
        {
            return SelftestComparisonRecords.ReadAuthenticated(digest, readObject, authenticated);
        }
        List<SelftestExecutionRowResult> results = [];
        foreach (DeclaredSelftestRow row in roster.Fixtures)
        {
            string fixtureId = row.FixtureId;
            if (row.IsExact)
            {
                results.Add(callbacks.ExecuteExact(row, selected ?? roster.AdmittedRoutes[0], ReadVerifiedObject));
                continue;
            }
            ExecutionConfiguration route = roster.AdmittedRoutes.Single(candidate =>
                fixtureId.EndsWith("__" + SelftestComparisonRecords.RouteSha256(candidate), StringComparison.Ordinal)
            );
            if (selected is not null && route != selected)
            {
                continue;
            }
            SelftestNumericalExecutionResult numerical = callbacks.ExecuteNumerical(row, route, ReadVerifiedObject);
            results.Add(
                new(fixtureId, null, numerical.Comparisons)
                {
                    ExpectedIdentities = numerical.Expected,
                    ObservedIdentities = numerical.Observed,
                }
            );
        }
        return new(new(results));
    }
}
