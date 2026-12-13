using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.Linq;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Immutable advisory selections; execution remains the explicit reset transaction.</summary>
internal sealed class DiagnosticResetPlan : IEquatable<DiagnosticResetPlan>
{
    private readonly ReadOnlyCollection<NeuronCoordinate> selections;

    internal DiagnosticResetPlan(
        string configurationSha256,
        string inspectionIdentitySha256,
        string policyIdentitySha256,
        NeuronCoordinate[] selections
    )
    {
        AdvisoryOnly = true;
        ConfigurationSha256 = DiagnosticIdentity.RequireSha256(
            configurationSha256,
            "Diagnostic reset-plan configuration"
        );
        InspectionIdentitySha256 = DiagnosticIdentity.RequireSha256(
            inspectionIdentitySha256,
            "Diagnostic reset-plan inspection"
        );
        PolicyIdentitySha256 = DiagnosticIdentity.RequireSha256(policyIdentitySha256, "Diagnostic reset policy");
        ArgumentNullException.ThrowIfNull(selections);
        this.selections = Array.AsReadOnly((NeuronCoordinate[])selections.Clone());
    }

    internal bool AdvisoryOnly { get; }

    internal string ConfigurationSha256 { get; }

    internal string InspectionIdentitySha256 { get; }

    internal string PolicyIdentitySha256 { get; }

    internal IReadOnlyList<NeuronCoordinate> Selections => selections;

    public bool Equals(DiagnosticResetPlan? other)
    {
        return other is not null
            && AdvisoryOnly == other.AdvisoryOnly
            && string.Equals(ConfigurationSha256, other.ConfigurationSha256, StringComparison.Ordinal)
            && string.Equals(InspectionIdentitySha256, other.InspectionIdentitySha256, StringComparison.Ordinal)
            && string.Equals(PolicyIdentitySha256, other.PolicyIdentitySha256, StringComparison.Ordinal)
            && selections.SequenceEqual(other.selections);
    }

    public override bool Equals(object? value)
    {
        return value is DiagnosticResetPlan other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(AdvisoryOnly);
        hash.Add(ConfigurationSha256, StringComparer.Ordinal);
        hash.Add(InspectionIdentitySha256, StringComparer.Ordinal);
        hash.Add(PolicyIdentitySha256, StringComparer.Ordinal);
        foreach (NeuronCoordinate selection in selections)
        {
            hash.Add(selection);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(DiagnosticResetPlan? left, DiagnosticResetPlan? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(DiagnosticResetPlan? left, DiagnosticResetPlan? right)
    {
        return !(left == right);
    }
}
