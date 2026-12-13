using System.Collections.Generic;
using System.Text.Json;
using Kamerton.Contracts.V1;
using Kamerton.Educational.Configuration;
using Kamerton.Educational.Runner.Artifact;
using Kamerton.Educational.Runner.Executions;
using Kamerton.RunnerSupport;
using Kamerton.RunnerSupport.Publication;
using Xunit;

namespace Kamerton.Educational.Tests.Capability;

/// <summary>Verifies capability-specific report publication rules.</summary>
public sealed class CapabilityReportOutcomeTests
{
    /// <summary>Verifies a successful capability report carries its result and evidence.</summary>
    [Fact]
    public void ShouldClassifySuccessWhenCapabilitiesResultAndEvidenceAreBound()
    {
        // Given: A successful capabilities report with its result and retained evidence
        EngineReport report = CreateReport(CapabilityResultTestData.CreateResult());

        // When: The report outcome is classified
        ArtifactReportClassification observed = ArtifactReportOutcome.Classify(report);

        // Then: The report is a valid successful outcome
        Assert.Equal(ArtifactReportClassification.Success, observed);
    }

    /// <summary>Verifies a successful capability report cannot omit its result.</summary>
    [Fact]
    public void ShouldRejectReportWhenSuccessfulCapabilitiesResultIsMissing()
    {
        // Given: A successful capabilities report without its required result
        EngineReport report = CreateReport(capabilities: null);

        // When: The report outcome is classified
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Classification rejects the missing result
        Assert.Throws<ArtifactWriteException>(Act);
    }

    /// <summary>Verifies an executable capability route cannot report an empty denominator.</summary>
    [Fact]
    public void ShouldRejectReportWhenExecutableCapabilitiesResultIsEmpty()
    {
        // Given: A successful capabilities report with no executable device row
        CapabilitiesResult capabilities = new(
            ProtocolConstants.ContractId,
            [],
            [],
            CapabilityResultTestData.Sha256,
            []
        );
        EngineReport report = CreateReport(capabilities);

        // When: The educational runner validates its executable route denominator
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: The empty result is rejected instead of blessing zero evidence
        Assert.Throws<ArtifactWriteException>(Act);
    }

    /// <summary>Verifies a capability result cannot outlive its retained evidence output.</summary>
    [Fact]
    public void ShouldRejectReportWhenCapabilitiesEvidenceOutputIsMissing()
    {
        // Given: A populated capability result with no retained capability-evidence output
        EngineReport report = CreateReport(CapabilityResultTestData.CreateResult(), includeCapabilityEvidence: false);

        // When: The report outcome validates its retained evidence binding
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Publication rejects the unauthenticated capability result
        Assert.Throws<ArtifactWriteException>(Act);
    }

    /// <summary>Verifies that other verbs cannot carry a capabilities result.</summary>
    [Fact]
    public void ShouldRejectReportWhenNonCapabilitiesVerbCarriesResult()
    {
        // Given: A successful selftest report carrying a foreign capability result
        EngineReport report = CreateReport(CapabilityResultTestData.CreateResult(), verb: "selftest");

        // When: The report outcome is classified
        void Act()
        {
            ArtifactReportOutcome.Classify(report);
        }

        // Then: Classification rejects the foreign result
        Assert.Throws<ArtifactWriteException>(Act);
    }

    private static EngineReport CreateReport(
        CapabilitiesResult? capabilities,
        bool includeCapabilityEvidence = true,
        string verb = "capabilities"
    )
    {
        ExecutionConfiguration execution = ExecutionConfigurationMapper.ToProtocol(
            new ValidatedExecutionConfiguration(EducationalExecutionProfile.Fp32Diagnostic)
        );
        using JsonDocument provenance = JsonDocument.Parse("{\"test\":true}");
        IReadOnlyList<ArtifactReference> outputs =
            includeCapabilityEvidence && capabilities is not null
                ? [CapabilityResultTestData.CreateEvidenceArtifact()]
                : [];
        return new EngineReport(
            ProtocolConstants.ContractId,
            "request-1",
            new string('0', 64),
            verb,
            ProtocolConstants.SuccessStatus,
            ProtocolConstants.SuccessExitCode,
            execution,
            execution,
            [],
            outputs,
            null,
            null,
            capabilities,
            provenance.RootElement
        );
    }
}
