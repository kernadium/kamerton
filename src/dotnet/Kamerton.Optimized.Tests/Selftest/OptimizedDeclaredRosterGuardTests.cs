using System;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>Checks missing build-owned fixtures cannot become a successful capability claim.</summary>
public sealed class OptimizedDeclaredRosterGuardTests
{
    /// <summary>Checks a resource-less owner cannot acquire the restored production inventory.</summary>
    [Fact]
    public void ShouldRefuseBuildAdmissionWhenAssemblyHasNoRetainedInventory()
    {
        // Given: The test assembly has no production inventory resources.
        System.Reflection.Assembly owner = typeof(OptimizedDeclaredRosterGuardTests).Assembly;
        ExecutionConfiguration[] routes =
        [
            ProtocolJson
                .DeserializeRequest(
                    System.Text.Encoding.UTF8.GetBytes(OptimizedRunnerTestContext.CapabilitiesRequestJson)
                )
                .RequestedExecution,
        ];

        // When: The production reader authenticates that resource-less owner.
        System.IO.IOException error = Assert.Throws<System.IO.IOException>(() =>
            DeclaredSelftestRoster.ReadEmbedded(owner, routes)
        );

        // Then: Missing evidence remains absent, not a synthetic successful declaration.
        Assert.Contains("not retained", error.Message, StringComparison.Ordinal);
        Assert.DoesNotContain(owner.GetManifestResourceNames(), name =>
            name.EndsWith(".Selftest.Inventory", StringComparison.Ordinal)
        );
    }
}
