using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using Xunit;

namespace Kamerton.Educational.Tests.Runner;

/// <summary>Verifies operation-specific error outcome rules.</summary>
public sealed class OperationErrorOutcomeTests
{
    /// <summary>Verifies operation-not-implemented belongs only to report-first failure.</summary>
    /// <param name="status">The invalid non-failure status.</param>
    /// <param name="exitCode">The matching non-failure exit code.</param>
    [Theory]
    [InlineData("usage_or_configuration_error", 2, Label = "usage")]
    [InlineData("non_finite", 3, Label = "non-finite")]
    [InlineData("io_or_format_error", 4, Label = "io-or-format")]
    public void ShouldRejectReportWhenOperationNotImplementedUsesNonfailureStatus(string status, int exitCode)
    {
        // Given: An operation-not-implemented error paired with another error classification
        ProtocolError error = new(
            ProtocolConstants.OperationNotImplementedReasonCode,
            "The route is unfinished.",
            "dotnet_educational.selftest"
        );
        EngineReport report = CreateReport(status, exitCode, error);

        // When: The report outcome validates reason-to-classification affinity
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: The diagnostic cannot masquerade as caller, numeric, or I/O failure
        Assert.Throws<ArtifactWriteException>(Act);
    }

    /// <summary>Verifies report publication resolves a currently unfinished reached route.</summary>
    /// <param name="reachedRoute">The unavailable unimplemented route.</param>
    [Theory]
    [InlineData("dotnet_educational.unknown", Label = "unregistered")]
    [InlineData("dotnet_educational.capabilities", Label = "implemented-capability-route")]
    [InlineData("dotnet_educational.forward", Label = "different-registered-verb")]
    public void ShouldRejectReportWhenOperationNotImplementedRouteIsUnavailable(string reachedRoute)
    {
        // Given: A report-first failure naming a route unavailable to unfinished operations
        ProtocolError error = new(
            ProtocolConstants.OperationNotImplementedReasonCode,
            "The route is unfinished.",
            reachedRoute
        );
        EngineReport report = CreateReport(ProtocolConstants.FailedStatus, ProtocolConstants.FailedExitCode, error);

        // When: The implementation validates the route against its reachable registry
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Publication rejects an unregistered reached route
        Assert.Throws<ArtifactWriteException>(Act);
    }

    /// <summary>Verifies an unfinished verb cannot hide behind another failure reason.</summary>
    [Fact]
    public void ShouldRejectReportWhenUnimplementedVerbUsesDifferentFailureReason()
    {
        // Given: An unfinished selftest report carrying a generic operation failure
        ProtocolError error = new("test_error", "The test failed.");
        EngineReport report = CreateReport(ProtocolConstants.FailedStatus, ProtocolConstants.FailedExitCode, error);

        // When: The report outcome validates the unfinished-operation affinity
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Publication requires the exact operation-not-implemented diagnostic
        Assert.Throws<ArtifactWriteException>(Act);
    }

    private static EngineReport CreateReport(string status, int exitCode, ProtocolError error)
    {
        ExecutionConfiguration execution = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        using JsonDocument provenance = JsonDocument.Parse("{\"test\":true}");
        return new EngineReport(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            "selftest",
            status,
            exitCode,
            execution,
            execution,
            [],
            [],
            null,
            error,
            null,
            provenance.RootElement
        );
    }
}
