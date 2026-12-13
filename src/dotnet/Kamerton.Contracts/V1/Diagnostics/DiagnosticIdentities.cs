using System;
using System.Collections.Generic;
using System.Security.Cryptography;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Read-only identity projection consumed by the shared inspection authenticator.</summary>
internal interface IDiagnosticMetricIdentity
{
    string EvaluationIdentitySha256 { get; }

    DiagnosticFieldDefinition Field { get; }

    DiagnosticSubjectId SubjectId { get; }
}

internal static class DiagnosticFormulaEvaluationIdentity
{
    internal static string Compute(
        string configurationSha256,
        string snapshotIdentitySha256,
        DiagnosticSubjectId subjectId,
        DiagnosticFieldDefinition field,
        DiagnosticEvidenceDisposition disposition,
        DiagnosticRawNumbers? rawNumbers,
        DiagnosticProvenance? provenance,
        DiagnosticUnavailableReason? unavailableReason
    )
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        DiagnosticHash.AppendText(hash, "kamerton.diagnostic-formula-evaluation/v1");
        DiagnosticHash.AppendText(hash, configurationSha256);
        DiagnosticHash.AppendText(hash, snapshotIdentitySha256);
        DiagnosticHash.AppendText(hash, subjectId.CanonicalIdentity);
        DiagnosticHash.AppendText(hash, field.FieldId.Value);
        DiagnosticHash.AppendText(hash, field.FormulaId.Value);
        DiagnosticHash.AppendText(hash, disposition.ToString());
        DiagnosticHash.AppendText(hash, provenance?.IdentitySha256 ?? "no_evidence");
        DiagnosticHash.AppendText(hash, unavailableReason?.ReasonCode ?? "evidence_available");
        DiagnosticHash.AppendText(hash, unavailableReason?.Message ?? "evidence_available");
        for (int componentIndex = 0; componentIndex < field.Components.Count; componentIndex++)
        {
            DiagnosticHash.AppendText(hash, field.Components[componentIndex].Identity);
            DiagnosticHash.AppendText(hash, field.Components[componentIndex].NumericKind.ToString());
            if (rawNumbers is not null)
            {
                DiagnosticHash.AppendRawValue(hash, rawNumbers.Values[componentIndex]);
            }
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}

internal static class DiagnosticInspectionIdentity
{
    internal static string Compute(
        string registryVersion,
        string configurationSha256,
        string snapshotIdentitySha256,
        IReadOnlyList<IDiagnosticMetricIdentity> metrics
    )
    {
        using IncrementalHash hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        DiagnosticHash.AppendText(hash, "kamerton.diagnostic-inspection/v1");
        DiagnosticHash.AppendText(hash, registryVersion);
        DiagnosticHash.AppendText(hash, configurationSha256);
        DiagnosticHash.AppendText(hash, snapshotIdentitySha256);
        foreach (IDiagnosticMetricIdentity metric in metrics)
        {
            DiagnosticHash.AppendText(hash, metric.SubjectId.CanonicalIdentity);
            DiagnosticHash.AppendText(hash, metric.Field.FieldId.Value);
            DiagnosticHash.AppendText(hash, metric.EvaluationIdentitySha256);
        }

        return Convert.ToHexStringLower(hash.GetHashAndReset());
    }
}
