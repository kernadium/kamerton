using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Educational.Runner.Capability;
using Kamerton.Educational.Runner.Operation;
using Kamerton.Educational.Runner.Selftest;
using Kamerton.RunnerSupport.Publication;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Educational.Runner.Artifact;

/// <summary>Validates the closed status, process-exit, and outcome-payload taxonomy.</summary>
internal static class ArtifactReportOutcome
{
    internal static bool IsSuccess(EngineReport report)
    {
        return Classify(report) == ArtifactReportClassification.Success;
    }

    internal static ArtifactReportClassification Classify(EngineReport report)
    {
        return ProtocolReportOutcome.Classify(
            report,
            ValidateEnginePayload,
            "Report outcome payloads do not match its verb and classification."
        );
    }

    private static bool ValidateEnginePayload(EngineReport report, ArtifactReportClassification classification)
    {
        return HasExpectedCapabilityPayload(report, classification)
            && ProtocolReportOutcome.HasValidOperationFailure(
                report,
                classification,
                OperationRouteRegistry.IsUnimplementedVerb(report.Verb),
                () =>
                    SelftestRuntimeResources.IsExecutionReport(report, () =>
                        DeclaredSelftestRoster.ReadEmbedded(
                            typeof(EducationalSelftestOperation).Assembly,
                            CapabilityQueryOperation.SelftestRoutes
                        )
                    ),
                _ => OperationRouteRegistry.IsRegisteredForVerb(report.Verb, report.Error?.ReachedRoute)
            );
    }

    private static bool HasExpectedCapabilityPayload(EngineReport report, ArtifactReportClassification classification)
    {
        bool successfulCapabilities =
            classification == ArtifactReportClassification.Success
            && string.Equals(report.Verb, "capabilities", StringComparison.Ordinal);
        return successfulCapabilities
            ? report.Capabilities is { DeviceRows.Count: > 0 } && CapabilityReportBinding.IsValid(report)
            : report.Capabilities is null;
    }
}
