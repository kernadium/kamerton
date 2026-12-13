using System;
using Kamerton.Contracts.V1;
using Kamerton.Optimized.Engine;
using Kamerton.Optimized.Kernels.Kernel;
using Kamerton.Optimized.Runner;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.SnapshotArtifacts.Selftest;
using Kamerton.TestSupport.Selftest;
using Xunit;
using static Kamerton.Optimized.Tests.Selftest.OptimizedSelftestExecutionTestData;

namespace Kamerton.Optimized.Tests.Selftest;

/// <summary>Prepared runtime resources, report publication and closed failures without public dispatch.</summary>
public sealed class OptimizedSelftestRuntimeTests : SelftestRuntimeSuite
{
    /// <summary>A provider-side kernel refusal maps to format error rather than a usage argument error.</summary>
    [Fact]
    public void ShouldPublishFormatFailureWhenProviderKernelRefuses()
    {
        // Given: an admitted request whose prepared provider raises a kernel dimension mismatch.
        KernelException error = new(KernelException.DimensionMismatch, "Provider refused prepared extent.");

        // When: private composition receives the typed kernel refusal.
        // Then: it publishes exit 4 without completed selftest evidence.
        AssertClosedFailurePublished(error, expectedExit: 4);
    }

    internal override string ExpectedRosterSha256 => Roster().Sha256;

    internal override string ExpectedStrictScalarPredicateId =>
        CapabilityRegistry.DotNetOptimizedStrictScalarSemantics.PredicateId;

    internal override byte[] ReadNamedResource(string name)
    {
        System.Reflection.Assembly owner = name.StartsWith("Kamerton.SnapshotArtifacts.", StringComparison.Ordinal)
            ? typeof(DeclaredSelftestRoster).Assembly
            : typeof(OptimizedSelftestOperation).Assembly;
        return DeclaredSelftestRoster.ReadResource(owner, name);
    }

    internal override Exception CreateFailedProviderException()
    {
        OptimizedStrictScalarAssessment assessment = OptimizedStrictScalarAssessment.Evaluate();
        ulong[] witnesses = assessment.ObservedBits.ToArray();
        witnesses[0] ^= 1;
        return new StrictNormalMathProviderRefusedException(new(new(witnesses, assessment.RuntimeIdentity)));
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteProductionResources()
    {
        OptimizedBatchFixture fixture = new();
        return (OptimizedSelftestOperation.Execute(fixture.Request), fixture.ReportPath, fixture);
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteAdmitted(
        Func<string, byte[]>? readResource
    )
    {
        OptimizedBatchFixture fixture = new();
        return (OptimizedAdmittedRequestExecution.Execute(fixture.Request, readResource), fixture.ReportPath, fixture);
    }

    internal override (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteRefusal(
        Func<string, byte[]> readResource
    )
    {
        OptimizedBatchFixture fixture = new();
        return (OptimizedSelftestOperation.Execute(fixture.Request, readResource), fixture.ReportPath, fixture);
    }
}
