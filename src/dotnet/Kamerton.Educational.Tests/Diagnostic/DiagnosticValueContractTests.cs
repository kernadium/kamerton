using System;
using System.Collections.Generic;
using System.Linq;
using Kamerton.Contracts.V1.Diagnostics;
using Xunit;

namespace Kamerton.Educational.Tests.Diagnostic;

/// <summary>Checks shared diagnostic value ownership and ordered typed-result contracts.</summary>
public sealed class DiagnosticValueContractTests
{
    private static readonly string Identity = new('a', 64);
    private static readonly string OtherIdentity = new('b', 64);

    /// <summary>The captured field definition cannot change beneath result validation.</summary>
    [Fact]
    public void ShouldRetainFieldComponentsWhenCallerReplacesRegistryArray()
    {
        // Given: a copied definition of the real two-component gate field.
        DiagnosticFieldDefinition registered = Field("per_neuron.gate_open_rate");
        DiagnosticComponentDefinition[] source = [.. registered.Components];
        DiagnosticFieldDefinition captured = CopyField(registered, source);

        // When: the caller replaces an input component after constructing the definition.
        source[0] = new("foreign_count", DiagnosticNumericKind.UnsignedCount);
        Assert.Throws<NotSupportedException>(() =>
            ((IList<DiagnosticComponentDefinition>)captured.Components)[0] = source[0]
        );

        // Then: ordered components, complete definition equality, and hashing remain unchanged.
        Assert.Equal(registered, captured);
        Assert.Equal(registered.GetHashCode(), captured.GetHashCode());
        Assert.True(registered == captured);
        Assert.False(registered != captured);
        Assert.Equal("gate_open_rate", captured.Components[0].Identity);
    }

    /// <summary>A field cannot admit missing or ambiguous component identities.</summary>
    /// <param name="mutation">One malformed ordered component set.</param>
    [Theory]
    [InlineData("empty", Label = "empty-component-set")]
    [InlineData("missing", Label = "missing-component-definition")]
    [InlineData("duplicate", Label = "duplicate-component-identity")]
    public void ShouldRefuseDefinitionWhenComponentRosterIsMalformed(string mutation)
    {
        // Given: a lawful field identity paired with one invalid component roster.
        DiagnosticFieldDefinition field = Field("per_neuron.gate_open_rate");
        DiagnosticComponentDefinition[] components = mutation switch
        {
            "empty" => [],
            "missing" => [null!],
            "duplicate" => [field.Components[0], field.Components[0]],
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: the shared constructor admits the ordered typed definition.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() => CopyField(field, components));

        // Then: admission rejects before any formula can consume an ambiguous definition.
        Assert.Equal(
            mutation == "empty"
                ? "Diagnostic fields require typed result components."
                : "Diagnostic field component identities must be present and unique.",
            error.Message
        );
    }

    /// <summary>Ordered formula arity and numeric kinds are checked before capture.</summary>
    /// <param name="mutation">A real registered-field mismatch.</param>
    [Theory]
    [InlineData("short", Label = "missing-formula-component")]
    [InlineData("long", Label = "extra-formula-component")]
    [InlineData("kind", Label = "count-in-finite-component")]
    public void ShouldRefuseRawNumbersWhenValuesDisagreeWithRegisteredField(string mutation)
    {
        // Given: the real gate field requires exactly two finite components in registry order.
        DiagnosticFieldDefinition field = Field("per_neuron.gate_open_rate");
        DiagnosticRawValue[] values = mutation switch
        {
            "short" => [DiagnosticRawValue.Finite(0.5)],
            "long" => [DiagnosticRawValue.Finite(0.5), DiagnosticRawValue.Finite(0.25), DiagnosticRawValue.Finite(1)],
            "kind" => [DiagnosticRawValue.Finite(0.5), DiagnosticRawValue.Unsigned(1)],
            _ => throw new ArgumentOutOfRangeException(nameof(mutation)),
        };

        // When: ordered result admission uses that exact registered definition.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() => new DiagnosticRawNumbers(field, values));

        // Then: the reason distinguishes malformed extent from an incompatible component kind.
        Assert.Equal(
            mutation == "kind"
                ? "Diagnostic formula result kind disagrees with its ordered component."
                : "Diagnostic formula result arity disagrees with its component registry.",
            error.Message
        );
    }

    /// <summary>Nonfinite raw numbers cannot enter a diagnostic aggregate.</summary>
    /// <param name="value">One nonfinite binary64 category.</param>
    [Theory]
    [InlineData(double.NaN, Label = "nan")]
    [InlineData(double.PositiveInfinity, Label = "positive-infinity")]
    [InlineData(double.NegativeInfinity, Label = "negative-infinity")]
    public void ShouldRefuseFiniteValueWhenNumberIsNonfinite(double value)
    {
        // Given: a value that cannot be represented as finite diagnostic evidence.
        // When: the typed raw value is admitted rather than serialized or rounded.
        DiagnosticException error = Assert.Throws<DiagnosticException>(() => DiagnosticRawValue.Finite(value));

        // Then: the finite-number contract refuses that category explicitly.
        Assert.Equal("Diagnostic numbers must be finite.", error.Message);
    }

    /// <summary>Captured formula values cannot alias caller-owned storage.</summary>
    [Fact]
    public void ShouldRetainRawNumbersWhenCallerChangesSourceBuffer()
    {
        // Given: two ordered finite values and a separate equal result.
        DiagnosticFieldDefinition field = Field("per_neuron.gate_open_rate");
        DiagnosticRawValue[] values = [DiagnosticRawValue.Finite(0.5), DiagnosticRawValue.Finite(0.25)];
        DiagnosticRawNumbers captured = new(field, values);
        DiagnosticRawNumbers equivalent = new(field, values);

        // When: the original array and the exposed read-only view are offered mutation.
        values[0] = DiagnosticRawValue.Finite(1);
        Assert.Throws<NotSupportedException>(() => ((IList<DiagnosticRawValue>)captured.Values)[0] = values[0]);

        // Then: captured order and values remain equal, while the changed buffer is unequal.
        Assert.Equal(equivalent, captured);
        Assert.Equal(equivalent.GetHashCode(), captured.GetHashCode());
        Assert.NotEqual(new DiagnosticRawNumbers(field, values), captured);
        Assert.Equal(0.5, captured.Values[0].Number);
    }

    /// <summary>Count results retain their unsigned extent rather than coercing through binary64.</summary>
    [Fact]
    public void ShouldRetainExactCountWhenUnsignedValueExceedsBinary64IntegerPrecision()
    {
        // Given: the registry's count field and the largest supported unsigned representation.
        DiagnosticFieldDefinition field = Field("per_layer.dead_neuron_count");

        // When: that count enters its ordered typed-result contract.
        DiagnosticRawNumbers count = new(field, [DiagnosticRawValue.Unsigned(ulong.MaxValue)]);

        // Then: count identity retains every bit without using the finite-number member.
        Assert.Equal(ulong.MaxValue, Assert.Single(count.Values).Count);
        Assert.Equal(DiagnosticNumericKind.UnsignedCount, count.Values[0].NumericKind);
    }

    /// <summary>Inspection identity includes its ordered immutable metric collection.</summary>
    [Fact]
    public void ShouldRetainInspectionWhenCallerReplacesMetricArray()
    {
        // Given: a two-subject inspection and a separate equal aggregate.
        DiagnosticMetric first = Metric(0);
        DiagnosticMetric second = Metric(1);
        DiagnosticMetric[] source = [first, second];
        DiagnosticInspection captured = Inspection(source);
        DiagnosticInspection equivalent = Inspection([first, second]);

        // When: the caller replaces the array's first metric.
        source[0] = second;
        Assert.Throws<NotSupportedException>(() => ((IList<DiagnosticMetric>)captured.Metrics)[0] = second);

        // Then: captured metrics remain equal and ordered, not a mutable source-array view.
        Assert.Equal(equivalent, captured);
        Assert.Equal(equivalent.GetHashCode(), captured.GetHashCode());
        Assert.True(captured == equivalent);
        Assert.False(captured != equivalent);
        Assert.Equal(first, captured.Metrics[0]);
        Assert.NotEqual(Inspection([second, first]), captured);
        Assert.NotEqual(Inspection([first, second], OtherIdentity), captured);
    }

    /// <summary>Equal numeric results do not override a different snapshot or evidence variant.</summary>
    [Fact]
    public void ShouldDistinguishEvaluationWhenSnapshotOrEvidenceVariantDiffers()
    {
        // Given: a real field with two independently constructed equal observed evaluations.
        DiagnosticFieldDefinition field = Field("per_neuron.gate_open_rate");
        DiagnosticFormulaEvaluation baseline = Evaluation(field, Identity, observed: true);
        DiagnosticFormulaEvaluation equivalent = Evaluation(field, Identity, observed: true);

        // When: otherwise equal results name a different snapshot or missing-evidence variant.
        DiagnosticFormulaEvaluation differentSnapshot = Evaluation(field, OtherIdentity, observed: true);
        DiagnosticFormulaEvaluation unavailable = Evaluation(field, Identity, observed: false);

        // Then: equality and hash agree for equal values, without laundering either difference.
        Assert.Equal(equivalent, baseline);
        Assert.Equal(equivalent.GetHashCode(), baseline.GetHashCode());
        Assert.True(baseline == equivalent);
        Assert.False(baseline != equivalent);
        Assert.NotEqual(differentSnapshot, baseline);
        Assert.NotEqual(unavailable, baseline);
    }

    private static DiagnosticFieldDefinition Field(string suffix)
    {
        return DiagnosticFieldRegistry.All.Single(field => field.FieldId.Value == "diagnostics.raw.v1." + suffix);
    }

    private static DiagnosticFieldDefinition CopyField(
        DiagnosticFieldDefinition field,
        DiagnosticComponentDefinition[] components
    )
    {
        return new(field.FieldId, field.Level, field.FormulaId, field.ProvenanceClass, components);
    }

    private static DiagnosticMetric Metric(int member)
    {
        DiagnosticFieldDefinition field = Field("per_neuron.gate_open_rate");
        return new(
            new(DiagnosticLevel.PerNeuron, 0, member),
            field,
            DiagnosticEvidenceDisposition.Observed,
            new(field, [DiagnosticRawValue.Finite(0.5), DiagnosticRawValue.Finite(0.25)]),
            new(DiagnosticProvenanceClass.EngineSnapshot, Identity),
            null,
            Identity
        );
    }

    private static DiagnosticInspection Inspection(DiagnosticMetric[] metrics, string? snapshot = null)
    {
        return new(DiagnosticFieldRegistry.ContractId, Identity, snapshot ?? Identity, Identity, metrics);
    }

    private static DiagnosticFormulaEvaluation Evaluation(
        DiagnosticFieldDefinition field,
        string snapshot,
        bool observed
    )
    {
        return new(
            configurationSha256: Identity,
            snapshotIdentitySha256: snapshot,
            subjectId: new(DiagnosticLevel.PerNeuron, 0, 1),
            field: field,
            disposition: observed ? DiagnosticEvidenceDisposition.Observed : DiagnosticEvidenceDisposition.NoEvidence,
            rawNumbers: observed ? new(field, [DiagnosticRawValue.Finite(0.5), DiagnosticRawValue.Finite(0.25)]) : null,
            provenance: observed ? new(DiagnosticProvenanceClass.EngineSnapshot, Identity) : null,
            unavailableReason: observed
                ? null
                : DiagnosticUnavailableReason.From(DiagnosticUnavailableReasonCode.GateSourceUnavailable),
            evaluationIdentitySha256: Identity
        );
    }
}
