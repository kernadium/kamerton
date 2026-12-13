using System;
using Kamerton.Contracts.V1;

namespace Kamerton.RunnerSupport.Publication;

/// <summary>Closed protocol-report outcome classifications admitted for publication.</summary>
internal enum ArtifactReportClassification
{
    Success,
    Failed,
    UsageOrConfigurationError,
    NonFinite,
    IoOrFormatError,
    CapabilityRefused,
}

/// <summary>Shared protocol status, exit-code, and primary-payload outcome checks for report publication.</summary>
internal static class ProtocolReportOutcome
{
    internal static ArtifactReportClassification Classify(
        EngineReport report,
        Func<EngineReport, ArtifactReportClassification, bool> validateEnginePayload,
        string invalidPayloadMessage
    )
    {
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(validateEnginePayload);
        ArtifactReportClassification classification = (report.Status, report.ExitCode) switch
        {
            (ProtocolConstants.SuccessStatus, ProtocolConstants.SuccessExitCode) =>
                ArtifactReportClassification.Success,
            (ProtocolConstants.FailedStatus, ProtocolConstants.FailedExitCode) => ArtifactReportClassification.Failed,
            (ProtocolConstants.UsageOrConfigurationErrorStatus, ProtocolConstants.UsageOrConfigurationErrorExitCode) =>
                ArtifactReportClassification.UsageOrConfigurationError,
            (ProtocolConstants.NonFiniteStatus, ProtocolConstants.NonFiniteExitCode) =>
                ArtifactReportClassification.NonFinite,
            (ProtocolConstants.IoOrFormatErrorStatus, ProtocolConstants.IoOrFormatErrorExitCode) =>
                ArtifactReportClassification.IoOrFormatError,
            (ProtocolConstants.CapabilityRefusedStatus, ProtocolConstants.CapabilityRefusedExitCode) =>
                ArtifactReportClassification.CapabilityRefused,
            _ => throw InvalidOutcome("Report status and exit code are outside the closed outcome taxonomy."),
        };
        if (!HasExpectedPrimaryPayload(report, classification) || !validateEnginePayload(report, classification))
        {
            throw InvalidOutcome(invalidPayloadMessage);
        }

        return classification;
    }

    internal static bool HasValidOperationFailure(
        EngineReport report,
        ArtifactReportClassification classification,
        bool isUnimplementedVerb,
        Func<bool> isSelftestExecutionReport,
        Func<bool, bool> isAdmittedOperationNotImplemented
    )
    {
        ArgumentNullException.ThrowIfNull(report);
        ArgumentNullException.ThrowIfNull(isSelftestExecutionReport);
        ArgumentNullException.ThrowIfNull(isAdmittedOperationNotImplemented);
        bool operationNotImplemented = string.Equals(
            report.Error?.ReasonCode,
            ProtocolConstants.OperationNotImplementedReasonCode,
            StringComparison.Ordinal
        );
        bool requiresUnimplementedFailure =
            classification == ArtifactReportClassification.Failed
            && isUnimplementedVerb
            && !isSelftestExecutionReport();
        return operationNotImplemented
            ? classification == ArtifactReportClassification.Failed
                && isAdmittedOperationNotImplemented(requiresUnimplementedFailure)
            : !requiresUnimplementedFailure;
    }

    private static bool HasExpectedPrimaryPayload(EngineReport report, ArtifactReportClassification classification)
    {
        return classification switch
        {
            ArtifactReportClassification.Success => report.Refusal is null && report.Error is null,
            ArtifactReportClassification.CapabilityRefused => report.Refusal is not null && report.Error is null,
            ArtifactReportClassification.Failed
            or ArtifactReportClassification.UsageOrConfigurationError
            or ArtifactReportClassification.NonFinite
            or ArtifactReportClassification.IoOrFormatError => report.Refusal is null && report.Error is not null,
            _ => false,
        };
    }

    private static ArtifactWriteException InvalidOutcome(string message)
    {
        return new ArtifactWriteException(ArtifactWriteException.OutputSetMismatch, message);
    }
}
