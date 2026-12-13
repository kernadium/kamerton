using System;
using System.Collections.Generic;
using System.Collections.ObjectModel;

namespace Kamerton.Contracts.V1.Diagnostics;

internal enum DiagnosticLevel
{
    PerNeuron,
    PerWeightBlock,
    PerLayer,
}

internal enum DiagnosticProvenanceClass
{
    EngineSnapshot,
    OptimizerSnapshot,
    EngineAndOptimizerSnapshots,
}

internal enum DiagnosticNumericKind
{
    FiniteNumber,
    UnsignedCount,
}

internal sealed record DiagnosticFieldId
{
    private DiagnosticFieldId(string value)
    {
        Value = value;
    }

    internal string Value { get; }

    internal static DiagnosticFieldId FromRegistry(string value)
    {
        return !string.IsNullOrWhiteSpace(value) && value.StartsWith("diagnostics.raw.v1.", StringComparison.Ordinal)
            ? new DiagnosticFieldId(value)
            : throw new DiagnosticException(
                "Diagnostic field identity is outside the closed raw-v1 registry namespace."
            );
    }
}

internal sealed record DiagnosticFormulaId
{
    private DiagnosticFormulaId(string value)
    {
        Value = value;
    }

    internal string Value { get; }

    internal static DiagnosticFormulaId FromRegistry(string value)
    {
        return
            !string.IsNullOrWhiteSpace(value) && value.StartsWith("diagnostics.formula.v1.", StringComparison.Ordinal)
            ? new DiagnosticFormulaId(value)
            : throw new DiagnosticException(
                "Diagnostic formula identity is outside the closed raw-v1 registry namespace."
            );
    }
}

internal sealed record DiagnosticComponentDefinition
{
    internal DiagnosticComponentDefinition(string identity, DiagnosticNumericKind numericKind)
    {
        if (string.IsNullOrWhiteSpace(identity))
        {
            throw new DiagnosticException("Diagnostic component identity must be nonempty.");
        }

        Identity = identity;
        NumericKind = numericKind;
    }

    internal string Identity { get; }

    internal DiagnosticNumericKind NumericKind { get; }
}

internal sealed class DiagnosticFieldDefinition : IEquatable<DiagnosticFieldDefinition>
{
    private readonly ReadOnlyCollection<DiagnosticComponentDefinition> components;

    internal DiagnosticFieldDefinition(
        DiagnosticFieldId fieldId,
        DiagnosticLevel level,
        DiagnosticFormulaId formulaId,
        DiagnosticProvenanceClass provenanceClass,
        DiagnosticComponentDefinition[] components
    )
    {
        FieldId = fieldId ?? throw new ArgumentNullException(nameof(fieldId));
        FormulaId = formulaId ?? throw new ArgumentNullException(nameof(formulaId));
        ArgumentNullException.ThrowIfNull(components);
        if (components.Length == 0)
        {
            throw new DiagnosticException("Diagnostic fields require typed result components.");
        }

        HashSet<string> identities = [with(StringComparer.Ordinal)];
        foreach (DiagnosticComponentDefinition? component in components)
        {
            if (component is null || !identities.Add(component.Identity))
            {
                throw new DiagnosticException("Diagnostic field component identities must be present and unique.");
            }
        }

        Level = level;
        ProvenanceClass = provenanceClass;
        this.components = Array.AsReadOnly((DiagnosticComponentDefinition[])components.Clone());
    }

    internal IReadOnlyList<DiagnosticComponentDefinition> Components => components;

    internal DiagnosticFieldId FieldId { get; }

    internal DiagnosticFormulaId FormulaId { get; }

    internal DiagnosticLevel Level { get; }

    internal DiagnosticProvenanceClass ProvenanceClass { get; }

    public bool Equals(DiagnosticFieldDefinition? other)
    {
        if (
            other is null
            || FieldId != other.FieldId
            || FormulaId != other.FormulaId
            || Level != other.Level
            || ProvenanceClass != other.ProvenanceClass
            || components.Count != other.components.Count
        )
        {
            return false;
        }

        for (int componentIndex = 0; componentIndex < components.Count; componentIndex++)
        {
            if (components[componentIndex] != other.components[componentIndex])
            {
                return false;
            }
        }

        return true;
    }

    public override bool Equals(object? value)
    {
        return value is DiagnosticFieldDefinition other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        hash.Add(FieldId);
        hash.Add(Level);
        hash.Add(FormulaId);
        hash.Add(ProvenanceClass);
        foreach (DiagnosticComponentDefinition component in components)
        {
            hash.Add(component);
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(DiagnosticFieldDefinition? left, DiagnosticFieldDefinition? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(DiagnosticFieldDefinition? left, DiagnosticFieldDefinition? right)
    {
        return !(left == right);
    }
}

internal readonly record struct DiagnosticRawValue
{
    private DiagnosticRawValue(DiagnosticNumericKind numericKind, double number, ulong count)
    {
        NumericKind = numericKind;
        Number = number;
        Count = count;
    }

    internal ulong Count { get; }

    internal double Number { get; }

    internal DiagnosticNumericKind NumericKind { get; }

    internal static DiagnosticRawValue Finite(double value)
    {
        return double.IsFinite(value)
            ? new DiagnosticRawValue(DiagnosticNumericKind.FiniteNumber, value, 0)
            : throw new DiagnosticException("Diagnostic numbers must be finite.");
    }

    internal static DiagnosticRawValue Unsigned(ulong value)
    {
        return new DiagnosticRawValue(DiagnosticNumericKind.UnsignedCount, 0.0, value);
    }
}

internal sealed class DiagnosticRawNumbers : IEquatable<DiagnosticRawNumbers>
{
    private readonly ReadOnlyCollection<DiagnosticRawValue> values;

    internal DiagnosticRawNumbers(DiagnosticFieldDefinition field, ReadOnlySpan<DiagnosticRawValue> values)
    {
        ArgumentNullException.ThrowIfNull(field);
        if (values.Length != field.Components.Count)
        {
            throw new DiagnosticException("Diagnostic formula result arity disagrees with its component registry.");
        }

        DiagnosticRawValue[] captured = values.ToArray();
        for (int componentIndex = 0; componentIndex < captured.Length; componentIndex++)
        {
            if (captured[componentIndex].NumericKind != field.Components[componentIndex].NumericKind)
            {
                throw new DiagnosticException("Diagnostic formula result kind disagrees with its ordered component.");
            }
        }

        this.values = Array.AsReadOnly(captured);
    }

    internal IReadOnlyList<DiagnosticRawValue> Values => values;

    public bool Equals(DiagnosticRawNumbers? other)
    {
        if (other is null || values.Count != other.values.Count)
        {
            return false;
        }

        for (int valueIndex = 0; valueIndex < values.Count; valueIndex++)
        {
            DiagnosticRawValue left = values[valueIndex];
            DiagnosticRawValue right = other.values[valueIndex];
            if (
                left.NumericKind != right.NumericKind
                || (
                    left.NumericKind == DiagnosticNumericKind.UnsignedCount
                        ? left.Count != right.Count
                        : BitConverter.DoubleToInt64Bits(left.Number) != BitConverter.DoubleToInt64Bits(right.Number)
                )
            )
            {
                return false;
            }
        }

        return true;
    }

    public override bool Equals(object? value)
    {
        return value is DiagnosticRawNumbers other && Equals(other);
    }

    public override int GetHashCode()
    {
        HashCode hash = new();
        foreach (DiagnosticRawValue value in values)
        {
            hash.Add(value.NumericKind);
            if (value.NumericKind == DiagnosticNumericKind.UnsignedCount)
            {
                hash.Add(value.Count);
            }
            else
            {
                hash.Add(BitConverter.DoubleToInt64Bits(value.Number));
            }
        }

        return hash.ToHashCode();
    }

    public static bool operator ==(DiagnosticRawNumbers? left, DiagnosticRawNumbers? right)
    {
        return left is null ? right is null : left.Equals(right);
    }

    public static bool operator !=(DiagnosticRawNumbers? left, DiagnosticRawNumbers? right)
    {
        return !(left == right);
    }
}

internal enum DiagnosticEvidenceDisposition
{
    Observed,
    NoEvidence,
}

internal sealed record DiagnosticProvenance
{
    internal DiagnosticProvenance(DiagnosticProvenanceClass provenanceClass, string identitySha256)
    {
        ProvenanceClass = provenanceClass;
        IdentitySha256 = DiagnosticIdentity.RequireSha256(identitySha256, "Diagnostic provenance");
    }

    internal string IdentitySha256 { get; }

    internal DiagnosticProvenanceClass ProvenanceClass { get; }
}

internal static class DiagnosticIdentity
{
    internal static string RequireSha256(string value, string role)
    {
        ArgumentNullException.ThrowIfNull(value);
        return HexDigestFormat.IsLowerSha256(value)
            ? value
            : throw new DiagnosticException($"{role} identity must be 64 lowercase hexadecimal characters.");
    }
}
