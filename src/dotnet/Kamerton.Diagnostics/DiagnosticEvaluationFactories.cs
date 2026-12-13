using System;
using Kamerton.Contracts.V1.Diagnostics;

namespace Kamerton.Diagnostics;

/// <summary>The identity of the subject and field one diagnostic formula evaluates, in one configuration.</summary>
internal interface IDiagnosticFormulaSubject
{
    string ConfigurationSha256 { get; }
    string SnapshotIdentitySha256 { get; }
    DiagnosticSubjectId SubjectId { get; }
    DiagnosticFieldDefinition Field { get; }
}

/// <summary>Constructs formula results after engine-owned variant and identity validation.</summary>
internal static class DiagnosticFormulaEvaluationFactory
{
    internal static DiagnosticFormulaEvaluation Observed(
        IDiagnosticFormulaSubject request,
        DiagnosticRawNumbers rawNumbers,
        DiagnosticProvenance provenance
    )
    {
        ArgumentNullException.ThrowIfNull(rawNumbers);
        ArgumentNullException.ThrowIfNull(provenance);
        return Create(request, DiagnosticEvidenceDisposition.Observed, rawNumbers, provenance, unavailableReason: null);
    }

    internal static DiagnosticFormulaEvaluation NoEvidence(
        IDiagnosticFormulaSubject request,
        DiagnosticUnavailableReasonCode reasonCode
    )
    {
        return Create(
            request,
            DiagnosticEvidenceDisposition.NoEvidence,
            rawNumbers: null,
            provenance: null,
            DiagnosticUnavailableReason.From(reasonCode)
        );
    }

    private static DiagnosticFormulaEvaluation Create(
        IDiagnosticFormulaSubject request,
        DiagnosticEvidenceDisposition disposition,
        DiagnosticRawNumbers? rawNumbers,
        DiagnosticProvenance? provenance,
        DiagnosticUnavailableReason? unavailableReason
    )
    {
        ArgumentNullException.ThrowIfNull(request);
        bool observedVariant = rawNumbers is not null && provenance is not null && unavailableReason is null;
        bool unavailableVariant = rawNumbers is null && provenance is null && unavailableReason is not null;
        if (disposition == DiagnosticEvidenceDisposition.Observed ? !observedVariant : !unavailableVariant)
        {
            throw new DiagnosticException("Diagnostic disposition must carry exactly its registered evidence variant.");
        }

        string identity = DiagnosticFormulaEvaluationIdentity.Compute(
            request.ConfigurationSha256,
            request.SnapshotIdentitySha256,
            request.SubjectId,
            request.Field,
            disposition,
            rawNumbers,
            provenance,
            unavailableReason
        );
        return new DiagnosticFormulaEvaluation(
            request.ConfigurationSha256,
            request.SnapshotIdentitySha256,
            request.SubjectId,
            request.Field,
            disposition,
            rawNumbers,
            provenance,
            unavailableReason,
            identity
        );
    }
}

/// <summary>Captures metrics before engine-owned inspection identity construction.</summary>
internal static class DiagnosticInspectionFactory
{
    internal static DiagnosticInspection Create(
        string configurationSha256,
        string snapshotIdentitySha256,
        DiagnosticMetric[] metrics
    )
    {
        string registryVersion = DiagnosticFieldRegistry.ContractId;
        string configurationIdentity = DiagnosticIdentity.RequireSha256(
            configurationSha256,
            "Diagnostic inspection configuration"
        );
        string snapshotIdentity = DiagnosticIdentity.RequireSha256(
            snapshotIdentitySha256,
            "Diagnostic inspection snapshot"
        );
        ArgumentNullException.ThrowIfNull(metrics);
        DiagnosticMetric[] captured = (DiagnosticMetric[])metrics.Clone();
        string inspectionIdentity = DiagnosticInspectionIdentity.Compute(
            registryVersion,
            configurationIdentity,
            snapshotIdentity,
            captured
        );
        return new DiagnosticInspection(
            registryVersion,
            configurationIdentity,
            snapshotIdentity,
            inspectionIdentity,
            captured
        );
    }
}
