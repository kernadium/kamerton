using System;
using System.Collections.Generic;

namespace Kamerton.Contracts.V1.Diagnostics;

/// <summary>Closed, versioned roster of raw diagnostic fields and formula identities.</summary>
internal static class DiagnosticFieldRegistry
{
    internal const string ContractId = "kamerton:diagnostics-raw-fields:1.0";
    private static readonly DiagnosticFieldDefinition[] Fields =
    [
        Field(
            "per_neuron.activation_statistics",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("activation_mean"),
            Finite("activation_std"),
            Finite("activation_min"),
            Finite("activation_max")
        ),
        Field(
            "per_neuron.gradient_statistics",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("gradient_mean"),
            Finite("gradient_std"),
            Finite("gradient_norm")
        ),
        Field(
            "per_neuron.zero_fraction",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("zero_fraction")
        ),
        Field(
            "per_neuron.near_zero_fraction",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("near_zero_fraction")
        ),
        Field(
            "per_neuron.contribution_score",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("contribution_score")
        ),
        Field(
            "per_neuron.error_correlation_score",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("error_correlation_score")
        ),
        Field(
            "per_neuron.gate_open_rate",
            DiagnosticLevel.PerNeuron,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("gate_open_rate"),
            Finite("mean_sigmoid_gate")
        ),
        Field(
            "per_weight_block.absolute_mean",
            DiagnosticLevel.PerWeightBlock,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("weight_abs_mean"),
            Finite("gradient_abs_mean")
        ),
        Field(
            "per_weight_block.absolute_max",
            DiagnosticLevel.PerWeightBlock,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("weight_abs_max"),
            Finite("gradient_abs_max")
        ),
        Field(
            "per_weight_block.update_to_weight_ratio",
            DiagnosticLevel.PerWeightBlock,
            DiagnosticProvenanceClass.EngineAndOptimizerSnapshots,
            Finite("update_abs_mean"),
            Finite("update_to_weight_ratio")
        ),
        Field(
            "per_weight_block.moment_norms",
            DiagnosticLevel.PerWeightBlock,
            DiagnosticProvenanceClass.OptimizerSnapshot,
            Finite("adamw_m_norm"),
            Finite("adamw_v_norm")
        ),
        Field(
            "per_weight_block.quantization_error",
            DiagnosticLevel.PerWeightBlock,
            DiagnosticProvenanceClass.EngineAndOptimizerSnapshots,
            Finite("normalized_mean_round_trip_error")
        ),
        Field(
            "per_layer.activation_norm",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("activation_norm")
        ),
        Field(
            "per_layer.gradient_norm",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("gradient_norm")
        ),
        Field(
            "per_layer.weight_norm",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Finite("weight_norm")
        ),
        Field(
            "per_layer.update_norm",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineAndOptimizerSnapshots,
            Finite("update_norm")
        ),
        Field(
            "per_layer.dead_neuron_count",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Count("dead_neuron_count")
        ),
        Field(
            "per_layer.high_error_neuron_count",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Count("high_error_neuron_count")
        ),
        Field(
            "per_layer.saturation_count",
            DiagnosticLevel.PerLayer,
            DiagnosticProvenanceClass.EngineSnapshot,
            Count("saturation_count")
        ),
    ];

    internal static IReadOnlyList<DiagnosticFieldDefinition> All { get; } = Array.AsReadOnly(Fields);

    internal static IEnumerable<DiagnosticFieldDefinition> ForLevel(DiagnosticLevel level)
    {
        foreach (DiagnosticFieldDefinition field in Fields)
        {
            if (field.Level == level)
            {
                yield return field;
            }
        }
    }

    private static DiagnosticComponentDefinition Count(string identity)
    {
        return Component(identity, DiagnosticNumericKind.UnsignedCount);
    }

    private static DiagnosticComponentDefinition Finite(string identity)
    {
        return Component(identity, DiagnosticNumericKind.FiniteNumber);
    }

    private static DiagnosticFieldDefinition Field(
        string suffix,
        DiagnosticLevel level,
        DiagnosticProvenanceClass provenanceClass,
        params DiagnosticComponentDefinition[] components
    )
    {
        return new DiagnosticFieldDefinition(
            DiagnosticFieldId.FromRegistry("diagnostics.raw.v1." + suffix),
            level,
            DiagnosticFormulaId.FromRegistry("diagnostics.formula.v1." + suffix),
            provenanceClass,
            components
        );
    }

    private static DiagnosticComponentDefinition Component(string identity, DiagnosticNumericKind numericKind)
    {
        return new DiagnosticComponentDefinition(identity, numericKind);
    }
}
