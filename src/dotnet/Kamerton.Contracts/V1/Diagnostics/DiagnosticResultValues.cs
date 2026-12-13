using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Immutable output of one engine-owned diagnostic formula evaluation.</summary>
internal sealed class DiagnosticFormulaEvaluation : IEquatable<DiagnosticFormulaEvaluation>
{
    internal DiagnosticFormulaEvaluation(
        string configurationSha256,
        string snapshotIdentitySha256,
        DiagnosticSubjectId subjectId,
        DiagnosticFieldDefinition field,
        DiagnosticEvidenceDisposition disposition,
        DiagnosticRawNumbers? rawNumbers,
        DiagnosticProvenance? provenance,
        DiagnosticUnavailableReason? unavailableReason,
        string evaluationIdentitySha256
    )
    {
        ConfigurationSha256 = configurationSha256;
        SnapshotIdentitySha256 = snapshotIdentitySha256;
        SubjectId = subjectId;
        Field = field;
        Disposition = disposition;
        RawNumbers = rawNumbers;
        Provenance = provenance;
        UnavailableReason = unavailableReason;
        EvaluationIdentitySha256 = evaluationIdentitySha256;
    }

    internal string ConfigurationSha256 { get; }

    internal DiagnosticEvidenceDisposition Disposition { get; }

    internal string EvaluationIdentitySha256 { get; }

    internal DiagnosticFieldDefinition Field { get; }

    internal DiagnosticProvenance? Provenance { get; }

    internal DiagnosticRawNumbers? RawNumbers { get; }

    internal DiagnosticUnavailableReason? UnavailableReason { get; }

    internal string SnapshotIdentitySha256 { get; }

    internal DiagnosticSubjectId SubjectId { get; }

    public bool Equals(DiagnosticFormulaEvaluation? other)
    {
        return other is not null
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && string.Equals(SnapshotIdentitySha256, other.SnapshotIdentitySha256, StringComparison.Ordinal)
            && SubjectId == other.SubjectId
            && Field == other.Field
            && Disposition == other.Disposition
            && Equals(RawNumbers, other.RawNumbers)
            && Provenance == other.Provenance
            && UnavailableReason == other.UnavailableReason
            && string.Equals(EvaluationIdentitySha256, other.EvaluationIdentitySha256, StringComparison.Ordinal);
    }

    public override bool Equals(object? value)
    {
        return value is DiagnosticFormulaEvaluation other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(SnapshotIdentitySha256, StringComparer.Ordinal);
        hash.Add(SubjectId);
        hash.Add(Field);
        hash.Add(Disposition);
        hash.Add(RawNumbers);
        hash.Add(Provenance);
        hash.Add(UnavailableReason);
        hash.Add(EvaluationIdentitySha256, StringComparer.Ordinal);
        return hash.ToHashCode();
    }

    public static bool operator ==(DiagnosticFormulaEvaluation? left, DiagnosticFormulaEvaluation? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(DiagnosticFormulaEvaluation? left, DiagnosticFormulaEvaluation? right)
    {
        return !(left == right);
    }
}

/// <summary>One registered diagnostic cell and its exact evidence variant.</summary>
internal sealed record DiagnosticMetric(
    DiagnosticSubjectId SubjectId,
    DiagnosticFieldDefinition Field,
    DiagnosticEvidenceDisposition Disposition,
    DiagnosticRawNumbers? RawNumbers,
    DiagnosticProvenance? Provenance,
    DiagnosticUnavailableReason? UnavailableReason,
    string EvaluationIdentitySha256
) : IDiagnosticMetricIdentity;

/// <summary>Immutable registered diagnostic inspection with a precomputed identity.</summary>
internal sealed class DiagnosticInspection : IEquatable<DiagnosticInspection>
{
    private readonly ReadOnlyCollection<DiagnosticMetric> metrics;

    internal DiagnosticInspection(
        string registryVersion,
        string configurationSha256,
        string snapshotIdentitySha256,
        string inspectionIdentitySha256,
        DiagnosticMetric[] metrics
    )
    {
        RegistryVersion = registryVersion;
        ConfigurationSha256 = configurationSha256;
        SnapshotIdentitySha256 = snapshotIdentitySha256;
        InspectionIdentitySha256 = inspectionIdentitySha256;
        ArgumentNullException.ThrowIfNull(metrics);
        this.metrics = Array.AsReadOnly((DiagnosticMetric[])metrics.Clone());
    }

    internal string ConfigurationSha256 { get; }

    internal string InspectionIdentitySha256 { get; }

    internal IReadOnlyList<DiagnosticMetric> Metrics => metrics;

    internal string RegistryVersion { get; }

    internal string SnapshotIdentitySha256 { get; }

    public bool Equals(DiagnosticInspection? other)
    {
        return other is not null
            && string.Equals(RegistryVersion, other.RegistryVersion, StringComparison.Ordinal)
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && string.Equals(SnapshotIdentitySha256, other.SnapshotIdentitySha256, StringComparison.Ordinal)
            && string.Equals(InspectionIdentitySha256, other.InspectionIdentitySha256, StringComparison.Ordinal)
            && metrics.SequenceEqual(other.metrics);
    }

    public override bool Equals(object? value)
    {
        return value is DiagnosticInspection other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(RegistryVersion, StringComparer.Ordinal);
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(SnapshotIdentitySha256, StringComparer.Ordinal);
        hash.Add(InspectionIdentitySha256, StringComparer.Ordinal);
        foreach (DiagnosticMetric metric in metrics)
        {
            hash.Add(metric);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(DiagnosticInspection? left, DiagnosticInspection? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(DiagnosticInspection? left, DiagnosticInspection? right)
    {
        return !(left == right);
    }
}
