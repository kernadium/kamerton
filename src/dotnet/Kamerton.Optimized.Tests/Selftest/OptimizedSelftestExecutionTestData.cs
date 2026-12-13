using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Optimized.Configuration;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>
/// Retained dotnet_optimized selftest roster, envelope catalog and reference records shared by the selftest test
/// classes.
/// </summary>
internal static class OptimizedSelftestExecutionTestData
{
    internal static DeclaredSelftestRoster Roster(IReadOnlyList<ExecutionConfiguration>? routes = null)
    {
        return DeclaredSelftestRoster
            .ReadEmbeddedInventory(typeof(OptimizedSelftestOperation).Assembly)
            .Expand(routes ?? [ExecutionConfigurations.Float32Route, ExecutionConfigurations.BFloat16Route]);
    }

    internal static ElementaryEnvelopeCatalog Catalog()
    {
        return SelftestRuntimeResources.ReadEmbedded(typeof(OptimizedSelftestOperation).Assembly).Catalog;
    }

    internal static byte[] Read(string digest)
    {
        return DeclaredSelftestRoster.ReadResource(
            typeof(DeclaredSelftestRoster).Assembly,
            "Kamerton.SnapshotArtifacts.Selftest." + digest
        );
    }
}
