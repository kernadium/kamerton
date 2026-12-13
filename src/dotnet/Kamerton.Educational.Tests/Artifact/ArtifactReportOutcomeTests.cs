using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.Educational.Tests.Capability;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Publication;
using Xunit;

namespace Kamerton.Educational.Tests.Artifact;

/// <summary>Verifies the exhaustive report outcome and payload taxonomy.</summary>
public sealed class ArtifactReportOutcomeTests
{
    /// <summary>Verifies every admitted status/exit pair maps to exactly one classification.</summary>
    /// <param name="status">The protocol status.</param>
    /// <param name="exitCode">The process exit code.</param>
    /// <param name="expected">The expected closed classification.</param>
    [Theory]
    [InlineData("success", 0, "Success", Label = "success")]
    [InlineData("failed", 1, "Failed", Label = "failed")]
    [InlineData("usage_or_configuration_error", 2, "UsageOrConfigurationError", Label = "usage_or_configuration_error")]
    [InlineData("non_finite", 3, "NonFinite", Label = "non_finite")]
    [InlineData("io_or_format_error", 4, "IoOrFormatError", Label = "io_or_format_error")]
    [InlineData("capability_refused", 5, "CapabilityRefused", Label = "capability_refused")]
    public void ShouldClassifyReportWhenOutcomeTaxonomyIsValid(string status, int exitCode, string expected)
    {
        // Given: A report with a valid status, exit code, and matching payload shape.
        (bool includeRefusal, bool includeError) = ExpectedPayload(status);
        EngineReport report = CreateReport(status, exitCode, includeRefusal, includeError);

        // When: The report outcome is classified.
        ArtifactReportClassification observed = ArtifactReportOutcome.Classify(report);

        // Then: The classifier returns the expected closed taxonomy member.
        Assert.Equal(expected, observed.ToString());
    }

    /// <summary>Verifies every off-diagonal status/exit combination is rejected.</summary>
    /// <param name="status">The protocol status.</param>
    /// <param name="exitCode">A mismatched process exit code.</param>
    [Theory]
    [InlineData("success", 1, Label = "success_failed_exit")]
    [InlineData("success", 2, Label = "success_usage_exit")]
    [InlineData("success", 3, Label = "success_non_finite_exit")]
    [InlineData("success", 4, Label = "success_io_exit")]
    [InlineData("success", 5, Label = "success_refusal_exit")]
    [InlineData("failed", 0, Label = "failed_success_exit")]
    [InlineData("failed", 2, Label = "failed_usage_exit")]
    [InlineData("failed", 3, Label = "failed_non_finite_exit")]
    [InlineData("failed", 4, Label = "failed_io_exit")]
    [InlineData("failed", 5, Label = "failed_refusal_exit")]
    [InlineData("usage_or_configuration_error", 0, Label = "usage_success_exit")]
    [InlineData("usage_or_configuration_error", 1, Label = "usage_failed_exit")]
    [InlineData("usage_or_configuration_error", 3, Label = "usage_non_finite_exit")]
    [InlineData("usage_or_configuration_error", 4, Label = "usage_io_exit")]
    [InlineData("usage_or_configuration_error", 5, Label = "usage_refusal_exit")]
    [InlineData("non_finite", 0, Label = "non_finite_success_exit")]
    [InlineData("non_finite", 1, Label = "non_finite_failed_exit")]
    [InlineData("non_finite", 2, Label = "non_finite_usage_exit")]
    [InlineData("non_finite", 4, Label = "non_finite_io_exit")]
    [InlineData("non_finite", 5, Label = "non_finite_refusal_exit")]
    [InlineData("io_or_format_error", 0, Label = "io_success_exit")]
    [InlineData("io_or_format_error", 1, Label = "io_failed_exit")]
    [InlineData("io_or_format_error", 2, Label = "io_usage_exit")]
    [InlineData("io_or_format_error", 3, Label = "io_non_finite_exit")]
    [InlineData("io_or_format_error", 5, Label = "io_refusal_exit")]
    [InlineData("capability_refused", 0, Label = "refusal_success_exit")]
    [InlineData("capability_refused", 1, Label = "refusal_failed_exit")]
    [InlineData("capability_refused", 2, Label = "refusal_usage_exit")]
    [InlineData("capability_refused", 3, Label = "refusal_non_finite_exit")]
    [InlineData("capability_refused", 4, Label = "refusal_io_exit")]
    [InlineData("unknown", 0, Label = "unknown_status")]
    [InlineData("success", 9, Label = "unknown_exit")]
    public void ShouldRejectReportWhenStatusAndExitCodeDoNotMatch(string status, int exitCode)
    {
        // Given: A report whose status and process exit code do not match.
        (bool includeRefusal, bool includeError) = ExpectedPayload(status);
        EngineReport report = CreateReport(status, exitCode, includeRefusal, includeError);

        // When: The inconsistent report outcome is classified.
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Classification rejects the status-to-exit mismatch.
        ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
        Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
    }

    /// <summary>Verifies each valid pair rejects every invalid refusal/error payload shape.</summary>
    /// <param name="status">The protocol status.</param>
    /// <param name="exitCode">The matching process exit.</param>
    /// <param name="includeRefusal">Whether a refusal payload is injected.</param>
    /// <param name="includeError">Whether an error payload is injected.</param>
    [Theory]
    [InlineData("success", 0, true, false, Label = "success_refusal")]
    [InlineData("success", 0, false, true, Label = "success_error")]
    [InlineData("success", 0, true, true, Label = "success_both")]
    [InlineData("failed", 1, false, false, Label = "failed_neither")]
    [InlineData("failed", 1, true, false, Label = "failed_refusal")]
    [InlineData("failed", 1, true, true, Label = "failed_both")]
    [InlineData("capability_refused", 5, false, false, Label = "refusal_neither")]
    [InlineData("capability_refused", 5, false, true, Label = "refusal_error")]
    [InlineData("capability_refused", 5, true, true, Label = "refusal_both")]
    [InlineData("usage_or_configuration_error", 2, false, false, Label = "usage_neither")]
    [InlineData("usage_or_configuration_error", 2, true, false, Label = "usage_refusal")]
    [InlineData("usage_or_configuration_error", 2, true, true, Label = "usage_both")]
    [InlineData("non_finite", 3, false, false, Label = "non_finite_neither")]
    [InlineData("non_finite", 3, true, false, Label = "non_finite_refusal")]
    [InlineData("non_finite", 3, true, true, Label = "non_finite_both")]
    [InlineData("io_or_format_error", 4, false, false, Label = "io_neither")]
    [InlineData("io_or_format_error", 4, true, false, Label = "io_refusal")]
    [InlineData("io_or_format_error", 4, true, true, Label = "io_both")]
    public void ShouldRejectReportWhenOutcomePayloadShapeIsInvalid(
        string status,
        int exitCode,
        bool includeRefusal,
        bool includeError
    )
    {
        // Given: A valid status and exit pair with an invalid outcome payload shape.
        EngineReport report = CreateReport(status, exitCode, includeRefusal, includeError);

        // When: The malformed report outcome is classified.
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Classification rejects the refusal-or-error payload mismatch.
        ArtifactWriteException error = Assert.Throws<ArtifactWriteException>(Act);
        Assert.Equal(ArtifactWriteException.OutputSetMismatch, error.Code);
    }

    private static EngineReport CreateReport(string status, int exitCode, bool includeRefusal, bool includeError)
    {
        ExecutionConfiguration execution = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        using JsonDocument provenance = JsonDocument.Parse("{\"test\":true}");
        bool successful = string.Equals(status, ProtocolConstants.SuccessStatus, System.StringComparison.Ordinal);
        bool implementationStateOutcome =
            successful || string.Equals(status, ProtocolConstants.FailedStatus, System.StringComparison.Ordinal);
        CapabilitiesResult? capabilities = successful ? CapabilityResultTestData.CreateResult() : null;
        ArtifactReference[] outputs = successful ? [CapabilityResultTestData.CreateEvidenceArtifact()] : [];
        return new EngineReport(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            implementationStateOutcome ? "capabilities" : "selftest",
            status,
            exitCode,
            execution,
            execution,
            [],
            outputs,
            includeRefusal
                ? new CapabilityRefusal(
                    CapabilityRegistry.DotNetEducationalStrictScalarSemantics.UnsupportedReasonCode,
                    "The test capability predicate evaluated false.",
                    CapabilityRegistry.DotNetEducationalStrictScalarSemantics.PredicateId,
                    false
                )
                : null,
            includeError ? new ProtocolError("test_error", "The test failed.") : null,
            capabilities,
            provenance.RootElement
        );
    }

    private static (bool IncludeRefusal, bool IncludeError) ExpectedPayload(string status)
    {
        return status switch
        {
            ProtocolConstants.CapabilityRefusedStatus => (true, false),
            ProtocolConstants.FailedStatus
            or ProtocolConstants.UsageOrConfigurationErrorStatus
            or ProtocolConstants.NonFiniteStatus
            or ProtocolConstants.IoOrFormatErrorStatus => (false, true),
            _ => (false, false),
        };
    }
}
