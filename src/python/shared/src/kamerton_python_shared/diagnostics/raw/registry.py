"""Closed raw-field and deterministic diagnostic-subject registries."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from kamerton_canonical.configuration import (
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_python_shared.configuration.metadata import ModelDimensions, ParameterDescriptor

from .contracts import (
    DiagnosticComponentDefinition,
    DiagnosticFieldDefinition,
    DiagnosticLevel,
    DiagnosticNumericKind,
    DiagnosticProvenanceClass,
    DiagnosticSubjectId,
)
from .errors import DiagnosticError

DIAGNOSTIC_FIELD_REGISTRY_VERSION: Final = "kamerton:diagnostics-raw-fields:1.0"
# Contract: OPT-STATE-001's Q8 block extent also partitions weight diagnostics;
# changing it changes subject identity and block-level field aggregation.
WEIGHT_BLOCK_ELEMENT_COUNT: Final = 256
# Provenance: arbitrary source-local resource ceiling, not derived or measured.
# Bounds eagerly materialized diagnostic subjects; changing it changes admission
# and maximum subject allocation, not formulas or any protected numerical limit.
MAXIMUM_SUBJECT_COUNT: Final = 1_000_000


def _number(identity: str) -> DiagnosticComponentDefinition:
    return DiagnosticComponentDefinition(identity, DiagnosticNumericKind.FINITE_NUMBER)


def _count(identity: str) -> DiagnosticComponentDefinition:
    return DiagnosticComponentDefinition(identity, DiagnosticNumericKind.UNSIGNED_COUNT)


def _field(
    suffix: str,
    level: DiagnosticLevel,
    provenance: DiagnosticProvenanceClass,
    *components: DiagnosticComponentDefinition,
) -> DiagnosticFieldDefinition:
    return DiagnosticFieldDefinition(
        f"diagnostics.raw.v1.{suffix}",
        level,
        f"diagnostics.formula.v1.{suffix}",
        provenance,
        components,
    )


_ENGINE = DiagnosticProvenanceClass.ENGINE_SNAPSHOT
_OPTIMIZER = DiagnosticProvenanceClass.OPTIMIZER_SNAPSHOT
_COMBINED = DiagnosticProvenanceClass.ENGINE_AND_OPTIMIZER_SNAPSHOTS

DIAGNOSTIC_FIELDS: Final = (
    _field(
        "per_neuron.activation_statistics",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("activation_mean"),
        _number("activation_std"),
        _number("activation_min"),
        _number("activation_max"),
    ),
    _field(
        "per_neuron.gradient_statistics",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("gradient_mean"),
        _number("gradient_std"),
        _number("gradient_norm"),
    ),
    _field(
        "per_neuron.zero_fraction",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("zero_fraction"),
    ),
    _field(
        "per_neuron.near_zero_fraction",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("near_zero_fraction"),
    ),
    _field(
        "per_neuron.contribution_score",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("contribution_score"),
    ),
    _field(
        "per_neuron.error_correlation_score",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("error_correlation_score"),
    ),
    _field(
        "per_neuron.gate_open_rate",
        DiagnosticLevel.PER_NEURON,
        _ENGINE,
        _number("gate_open_rate"),
        _number("mean_sigmoid_gate"),
    ),
    _field(
        "per_weight_block.absolute_mean",
        DiagnosticLevel.PER_WEIGHT_BLOCK,
        _ENGINE,
        _number("weight_abs_mean"),
        _number("gradient_abs_mean"),
    ),
    _field(
        "per_weight_block.absolute_max",
        DiagnosticLevel.PER_WEIGHT_BLOCK,
        _ENGINE,
        _number("weight_abs_max"),
        _number("gradient_abs_max"),
    ),
    _field(
        "per_weight_block.update_to_weight_ratio",
        DiagnosticLevel.PER_WEIGHT_BLOCK,
        _COMBINED,
        _number("update_abs_mean"),
        _number("update_to_weight_ratio"),
    ),
    _field(
        "per_weight_block.moment_norms",
        DiagnosticLevel.PER_WEIGHT_BLOCK,
        _OPTIMIZER,
        _number("adamw_m_norm"),
        _number("adamw_v_norm"),
    ),
    _field(
        "per_weight_block.quantization_error",
        DiagnosticLevel.PER_WEIGHT_BLOCK,
        _COMBINED,
        _number("normalized_mean_round_trip_error"),
    ),
    _field(
        "per_layer.activation_norm",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _number("activation_norm"),
    ),
    _field(
        "per_layer.gradient_norm",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _number("gradient_norm"),
    ),
    _field(
        "per_layer.weight_norm",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _number("weight_norm"),
    ),
    _field(
        "per_layer.update_norm",
        DiagnosticLevel.PER_LAYER,
        _COMBINED,
        _number("update_norm"),
    ),
    _field(
        "per_layer.dead_neuron_count",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _count("dead_neuron_count"),
    ),
    _field(
        "per_layer.high_error_neuron_count",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _count("high_error_neuron_count"),
    ),
    _field(
        "per_layer.saturation_count",
        DiagnosticLevel.PER_LAYER,
        _ENGINE,
        _count("saturation_count"),
    ),
)


def fields_for(level: DiagnosticLevel) -> tuple[DiagnosticFieldDefinition, ...]:
    """Select the registered fields for one subject level without reordering."""

    return tuple(field for field in DIAGNOSTIC_FIELDS if field.level is level)


def weight_block_range(
    descriptor: ParameterDescriptor,
    block_ordinal: int,
) -> tuple[int, int]:
    """Resolve one consecutive 256-element matrix block or whole vector."""

    extent = descriptor.shape.checked_element_count
    blocks = (
        (extent + WEIGHT_BLOCK_ELEMENT_COUNT - 1) // WEIGHT_BLOCK_ELEMENT_COUNT
        if descriptor.kind == "matrix_weight"
        else 1
    )
    if type(block_ordinal) is not int or not 0 <= block_ordinal < blocks:
        raise DiagnosticError("diagnostic weight-block ordinal is outside the parameter")
    if descriptor.kind != "matrix_weight":
        return 0, extent
    first = block_ordinal * WEIGHT_BLOCK_ELEMENT_COUNT
    return first, min(WEIGHT_BLOCK_ELEMENT_COUNT, extent - first)


def create_subjects(
    model: ModelConfiguration,
) -> tuple[tuple[DiagnosticSubjectId, ...], ParameterShapePlan]:
    """Create neuron, parameter-block, and layer subjects in frozen order."""

    plan = plan_parameter_shapes(model)
    return subjects_from_plan(model, plan), plan


def subjects_from_plan(
    model: ModelDimensions,
    plan: Sequence[ParameterDescriptor],
    refusal_message: str = "diagnostic subject roster exceeds its resource bound",
) -> tuple[DiagnosticSubjectId, ...]:
    """Share roster order and extent only; each caller authenticates its own model/plan."""

    preliminary = model.block_count * model.intermediate_width + model.block_count + 1
    if preliminary > MAXIMUM_SUBJECT_COUNT:
        raise DiagnosticError(refusal_message)
    weight_blocks = tuple(
        (
            (descriptor.shape.checked_element_count + WEIGHT_BLOCK_ELEMENT_COUNT - 1)
            // WEIGHT_BLOCK_ELEMENT_COUNT
            if descriptor.kind == "matrix_weight"
            else 1
        )
        for descriptor in plan
    )
    if preliminary + sum(weight_blocks) > MAXIMUM_SUBJECT_COUNT:
        raise DiagnosticError(refusal_message)
    subjects = [
        DiagnosticSubjectId(DiagnosticLevel.PER_NEURON, block, neuron)
        for block in range(model.block_count)
        for neuron in range(model.intermediate_width)
    ]
    subjects.extend(
        DiagnosticSubjectId(DiagnosticLevel.PER_WEIGHT_BLOCK, parameter, block)
        for parameter, block_count in enumerate(weight_blocks)
        for block in range(block_count)
    )
    subjects.extend(
        DiagnosticSubjectId(DiagnosticLevel.PER_LAYER, layer, None)
        for layer in range(model.block_count + 1)
    )
    return tuple(subjects)
