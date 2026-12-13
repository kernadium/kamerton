using System;
using Kamerton.Contracts.V1;
using Kamerton.Contracts.V1.Capability;
using Kamerton.Diagnostics.Selftest;
using Kamerton.Optimized.Runner.Capability;
using Kamerton.Optimized.Runner.Selftest;
using Kamerton.RunnerSupport.Publication;
using Kamerton.SnapshotArtifacts.Selftest;

namespace Kamerton.Optimized.Runner.Artifact;

/// <summary>dotnet_optimized-owned validation of report outcomes admitted to shared publication mechanics.</summary>
internal static class OptimizedArtifactReportOutcome
{
    internal static bool IsSuccess(EngineReport report)
    {
        return ProtocolReportOutcome.Classify(
                report,
                ValidateEnginePayload,
                "Report outcome payloads do not match dotnet_optimized's verb and classification."
            ) == ArtifactReportClassification.Success;
    }

    private static bool ValidateEnginePayload(EngineReport report, ArtifactReportClassification classification)
    {
        return HasExpectedCapabilityPayload(report, classification)
            && ProtocolReportOutcome.HasValidOperationFailure(
                report,
                classification,
                OptimizedOperationRoutes.IsUnimplementedVerb(report.Verb),
                () =>
                    SelftestRuntimeResources.IsExecutionReport(report, () =>
                        DeclaredSelftestRoster.ReadEmbedded(
                            typeof(OptimizedSelftestOperation).Assembly,
                            OptimizedCapabilityQueryOperation.SelftestRoutes
                        )
                    ),
                requiresUnimplementedFailure =>
                    (
                        requiresUnimplementedFailure
                        || report.Verb
                            is "backward"
                                or "backward-from-cache"
                                or "train-step"
                                or "train"
                                or "reset-neurons"
                    ) && OptimizedOperationRoutes.IsRouteForVerb(report.Verb, report.Error?.ReachedRoute)
            );
    }

    private static bool HasExpectedCapabilityPayload(EngineReport report, ArtifactReportClassification classification)
    {
        return string.Equals(report.Verb, "capabilities", StringComparison.Ordinal)
            ? classification switch
            {
                ArtifactReportClassification.Success => report.Capabilities is { DeviceRows.Count: > 0 }
                    && CapabilityReportBinding.IsValid(report),
                ArtifactReportClassification.CapabilityRefused => false,
                _ => report.Capabilities is null,
            }
            : report.Capabilities is null;
    }
}
