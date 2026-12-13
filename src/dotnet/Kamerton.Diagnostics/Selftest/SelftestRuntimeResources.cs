using System;
using System.Reflection;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Diagnostics.Selftest;

/// <summary>
/// Exact authenticated build resources; contains neither engine dispatch nor inferred route admission.
/// </summary>
internal sealed record SelftestRuntimeResources(SelftestFixtureInventory Inventory, ElementaryEnvelopeCatalog Catalog)
{
    internal static SelftestRuntimeResources ReadEmbedded(Assembly owner, Func<string, byte[]>? readResource = null)
    {
        SelftestFixtureInventory inventory = DeclaredSelftestRoster.ReadEmbeddedInventory(owner, readResource);
        return new(inventory, RetainedEnvelopeCatalog.Read(inventory.ReadEnvelopeCatalog()));
    }

    internal static bool IsExecutionReport(EngineReport report, Func<DeclaredSelftestRoster> readRoster)
    {
        return SelftestReportBinding.HasClosedExecutionEvidence(report, readRoster);
    }
}
