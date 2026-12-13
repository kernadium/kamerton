using System;
using System.Collections.Generic;
using Kamerton.Contracts.V1;
using Kamerton.Diagnostics;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Tests.Selftest;

/// <summary>
/// Explicit retained reference input, not admission of this private producer or regeneration of expected bytes.
/// </summary>
internal static class EducationalSelftestExecutionTestData
{
    internal static DeclaredSelftestRoster Roster(IReadOnlyList<ExecutionConfiguration>? routes = null)
    {
        return DeclaredSelftestRoster
            .ReadEmbeddedInventory(typeof(EducationalSelftestOperation).Assembly)
            .Expand(routes ?? [EducationalExecution.Float32Route, EducationalExecution.BFloat16Route]);
    }

    internal static ElementaryEnvelopeCatalog Catalog()
    {
        return SelftestRuntimeResources.ReadEmbedded(typeof(EducationalSelftestOperation).Assembly).Catalog;
    }

    internal static byte[] Read(string digest)
    {
        return DeclaredSelftestRoster.ReadResource(
            typeof(DeclaredSelftestRoster).Assembly,
            "Kamerton.SnapshotArtifacts.Selftest." + digest
        );
    }

    internal static byte[] ReadNamedResource(string name)
    {
        System.Reflection.Assembly owner = name.StartsWith("Kamerton.SnapshotArtifacts.", StringComparison.Ordinal)
            ? typeof(DeclaredSelftestRoster).Assembly
            : typeof(EducationalSelftestOperation).Assembly;
        return DeclaredSelftestRoster.ReadResource(owner, name);
    }
}
