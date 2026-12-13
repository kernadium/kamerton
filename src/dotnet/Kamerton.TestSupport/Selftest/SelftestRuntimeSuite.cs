using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.SnapshotArtifacts.Selftest;
using Xunit;
using NonFiniteException = Kamerton.DataTypes.NonFiniteException;

namespace Kamerton.TestSupport.Selftest;

/// <summary>Shared prepared-resource selftest runtime checks executed against each engine.</summary>
public abstract class SelftestRuntimeSuite
{
    /// <summary>Private composition traverses actual shipped resources without activating public dispatch.</summary>
    [Fact]
    public void ShouldPublishSelftestReportWhenExplicitPreparedResourcesAreBound()
    {
        // Given: an admitted empty request and the exact in-tree build's shipped resource reader.
        // When: engine-owned dispatch loads authenticated inventory, executes and publishes report-last.
        (int exitCode, string reportPath, IDisposable cleanup) = ExecuteProductionResources();
        using (cleanup)
        {
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            JsonElement selftest = report.RootElement.GetProperty("provenance").GetProperty("selftest");
            JsonElement rows = selftest.GetProperty("results");

            // Then: four exact answers pass, both numerical rows lack evidence and no ordinary artifact is emitted.
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            Assert.Equal(ExpectedRosterSha256, selftest.GetProperty("fixture_roster_sha256").GetString());
            Assert.Equal(6, rows.GetArrayLength());
            Assert.Equal(4, rows.EnumerateArray().Count(row => row.GetProperty("verdict").GetString() == "passed"));
            Assert.Equal(
                2,
                rows.EnumerateArray().Count(row => row.GetProperty("verdict").GetString() == "no_evidence")
            );
            Assert.Equal(
                "selftest_failed",
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.Equal(0, report.RootElement.GetProperty("outputs").GetArrayLength());
            Assert.Single(Directory.GetFiles(Path.GetDirectoryName(reportPath)!));
        }
    }

    /// <summary>Resource failure is an I/O/format refusal, never a completed or partially published selftest.</summary>
    /// <param name="mutation">Missing identity or substituted catalog bytes.</param>
    [Theory]
    [InlineData("missing", Label = "missing-named-identity")]
    [InlineData("catalog", Label = "substituted-catalog")]
    public void ShouldPublishFormatFailureWhenPreparedResourceIsInvalid(string mutation)
    {
        // Given: an explicit named resource adapter that violates one retained input identity.
        byte[] InvalidResource(string name)
        {
            if (mutation == "missing")
            {
                throw new IOException("The prepared named identity is absent.");
            }

            byte[] bytes = ReadNamedResource(name);
            if (
                name.EndsWith(
                    SelftestFixtureInventory.Current.ReadEnvelopeCatalog().Identity.Sha256,
                    StringComparison.Ordinal
                )
            )
            {
                bytes[0] ^= 1;
            }

            return bytes;
        }

        // When: the actual private dispatch attempts runtime resource admission.
        (int exitCode, string reportPath, IDisposable cleanup) = ExecuteAdmitted(InvalidResource);
        using (cleanup)
        {
            // Then: the existing format report is published without completed selftest evidence.
            Assert.Equal(ProtocolConstants.IoOrFormatErrorExitCode, exitCode);
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            Assert.Equal(
                "invalid_selftest_artifact",
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
            string expectedMessage =
                mutation == "missing"
                    ? "The prepared named identity is absent."
                    : "Selftest retained object identity mismatch.";
            Assert.Contains(
                expectedMessage,
                report.RootElement.GetProperty("error").GetProperty("message").GetString(),
                StringComparison.Ordinal
            );
        }
    }

    /// <summary>Expected source/comparison failures publish the existing closed exception taxonomy.</summary>
    /// <param name="failure">One independently addressed exception kind.</param>
    /// <param name="expectedExit">Its existing process exit class.</param>
    [Theory]
    [InlineData("argument", 2, Label = "invalid-comparison-argument")]
    [InlineData("overflow", 2, Label = "checked-comparison-overflow")]
    [InlineData("state", 4, Label = "invalid-prepared-state")]
    [InlineData("nonfinite", 3, Label = "nonfinite")]
    public void ShouldPublishClosedFailureWhenPreparedExecutionRefuses(string failure, int expectedExit)
    {
        // Given: an admitted request and one expected failure at the resource/admission seam.
        Exception error = failure switch
        {
            "argument" => new ArgumentException("Invalid comparison control."),
            "overflow" => new OverflowException("Checked comparison extent."),
            "state" => new InvalidOperationException("Invalid retained comparison state."),
            "nonfinite" => new NonFiniteException("Nonfinite numerical refusal."),
            _ => throw new ArgumentException("Unknown expected failure."),
        };

        // When: private composition receives the actual typed failure.
        // Then: it publishes exactly the matching ordinary exit, without completed evidence.
        AssertClosedFailurePublished(error, expectedExit);
    }

    /// <summary>Strict scalar provider refusal publishes exit 5 with the engine's predicate identity.</summary>
    [Fact]
    public void ShouldPublishProviderRefusalWhenStrictScalarSemanticsFails()
    {
        // Given: an admitted request whose own scalar-semantics provider fails.
        Exception error = CreateFailedProviderException();

        // When: private composition receives the provider refusal.
        using JsonDocument report = ExecuteClosedFailure(error, expectedExit: 5);

        // Then: exit 5 records the engine's strict-scalar predicate refusal without selftest evidence.
        Assert.Equal(
            ExpectedStrictScalarPredicateId,
            report.RootElement.GetProperty("refusal").GetProperty("capability_predicate_id").GetString()
        );
        Assert.False(report.RootElement.GetProperty("refusal").GetProperty("predicate_value").GetBoolean());
    }

    /// <summary>Code readiness does not activate the unstamped production route.</summary>
    [Fact]
    public void ShouldRemainUnimplementedWhenNoPreparedResourcesAreBound()
    {
        // Given: ordinary dispatch without a prepared resource source.
        // When: the uninstalled selftest request reaches the existing runner.
        (int exitCode, string reportPath, IDisposable cleanup) = ExecuteAdmitted(null);
        using (cleanup)
        {
            using JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));

            // Then: installation remains held and no selftest evidence is invented.
            Assert.Equal(ProtocolConstants.FailedExitCode, exitCode);
            Assert.Equal(
                ProtocolConstants.OperationNotImplementedReasonCode,
                report.RootElement.GetProperty("error").GetProperty("reason_code").GetString()
            );
            Assert.Equal(
                JsonValueKind.Null,
                report.RootElement.GetProperty("provenance").GetProperty("selftest").ValueKind
            );
        }
    }

    internal void AssertClosedFailurePublished(Exception error, int expectedExit)
    {
        ExecuteClosedFailure(error, expectedExit).Dispose();
    }

    private JsonDocument ExecuteClosedFailure(Exception error, int expectedExit)
    {
        byte[] RefuseResource(string name)
        {
            throw error;
        }

        (int exit, string reportPath, IDisposable cleanup) = ExecuteRefusal(RefuseResource);
        using (cleanup)
        {
            JsonDocument report = JsonDocument.Parse(File.ReadAllBytes(reportPath));
            try
            {
                Assert.Equal(expectedExit, exit);
                Assert.Equal(expectedExit, report.RootElement.GetProperty("exit_code").GetInt32());
                Assert.Equal(
                    JsonValueKind.Null,
                    report.RootElement.GetProperty("provenance").GetProperty("selftest").ValueKind
                );
                return report;
            }
            catch
            {
                report.Dispose();
                throw;
            }
        }
    }

    internal abstract string ExpectedRosterSha256 { get; }

    internal abstract string ExpectedStrictScalarPredicateId { get; }

    internal abstract byte[] ReadNamedResource(string name);

    internal abstract Exception CreateFailedProviderException();

    internal abstract (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteProductionResources();

    internal abstract (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteAdmitted(
        Func<string, byte[]>? readResource
    );

    internal abstract (int ExitCode, string ReportPath, IDisposable Cleanup) ExecuteRefusal(
        Func<string, byte[]> readResource
    );
}
