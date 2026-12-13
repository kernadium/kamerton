"""OPT-AGE-001 cohort ownership derived only from the five-field parameter plan."""

from dataclasses import dataclass, replace
from typing import assert_never, cast, final

import numpy as np
from numpy.typing import NDArray

from ..data_type import FloatTensor
from .ports import (
    OptimizerError,
    OptimizerParameterMetadata,
    OptimizerParameterPlan,
    optimizer_parameter_specifications,
)

_MATRIX_RANK = 2
# GRAPH-001 fixes four parameter descriptors per residual block.
_PARAMETER_DESCRIPTORS_PER_BLOCK = 4
_TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS = 3
_TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS = 4


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class FreezeSelection:
    """Carry the exact request-local decimal-string cohort selection."""

    update_cohort_ordinals: tuple[str, ...]

    def __post_init__(self) -> None:
        if type(self.update_cohort_ordinals) is not tuple:
            raise OptimizerError(
                "update_cohort_ordinals must be a tuple of canonical decimal strings"
            )


@final
@dataclass(frozen=True, slots=True)
class OptimizerCohortLayout:
    """Cache graph dimensions authenticated from parameter descriptor shapes."""

    input_width: int
    model_width: int
    intermediate_width: int
    block_count: int
    output_width: int


ALL_COHORTS_ACTIVE = FreezeSelection(update_cohort_ordinals=())


def optimizer_cohort_layout(parameter_plan: OptimizerParameterPlan) -> OptimizerCohortLayout:
    """Derive OPT-AGE-001 dimensions through the lazy plan's public sequence surface."""

    specifications = optimizer_parameter_specifications(parameter_plan)
    descriptor_count = len(specifications)
    terminal_count = (
        _TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS
        if descriptor_count % _PARAMETER_DESCRIPTORS_PER_BLOCK == 0
        else _TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS
    )
    block_descriptor_count = descriptor_count - terminal_count
    if (
        block_descriptor_count < _PARAMETER_DESCRIPTORS_PER_BLOCK
        or block_descriptor_count % _PARAMETER_DESCRIPTORS_PER_BLOCK != 0
        or descriptor_count % _PARAMETER_DESCRIPTORS_PER_BLOCK
        not in (0, _TERMINAL_DESCRIPTOR_COUNT_WITHOUT_BIAS)
    ):
        raise OptimizerError("parameter plan has an invalid GRAPH-001 descriptor count")
    block_count = block_descriptor_count // _PARAMETER_DESCRIPTORS_PER_BLOCK
    input_projection = specifications[0]
    first_up_projection = specifications[2]
    final_normalization = specifications[1 + _PARAMETER_DESCRIPTORS_PER_BLOCK * block_count]
    output_projection = specifications[2 + _PARAMETER_DESCRIPTORS_PER_BLOCK * block_count]
    output_bias = (
        specifications[-1] if terminal_count == _TERMINAL_DESCRIPTOR_COUNT_WITH_BIAS else None
    )
    if (
        input_projection.graph_role != "input_projection_weight"
        or first_up_projection.graph_role != "block_up_projection_weight"
        or first_up_projection.block_ordinal != 0
        or final_normalization.graph_role != "final_normalization_scale"
        or output_projection.graph_role != "output_projection_weight"
        or (output_bias is not None and output_bias.graph_role != "output_projection_bias")
        or len(input_projection.shape) != _MATRIX_RANK
        or len(first_up_projection.shape) != _MATRIX_RANK
        or len(output_projection.shape) != _MATRIX_RANK
    ):
        raise OptimizerError("parameter plan has invalid cohort-bearing descriptors")
    model_width, input_width = input_projection.shape
    output_width, output_model_width = output_projection.shape
    intermediate_width = first_up_projection.shape[0]
    if (
        first_up_projection.shape[1] != model_width
        or output_model_width != model_width
        or final_normalization.shape != (model_width,)
        or (output_bias is not None and output_bias.shape != (output_width,))
    ):
        raise OptimizerError("parameter plan has inconsistent cohort dimensions")
    return OptimizerCohortLayout(
        input_width=input_width,
        model_width=model_width,
        intermediate_width=intermediate_width,
        block_count=block_count,
        output_width=output_width,
    )


def cohort_count(parameter_plan: OptimizerParameterPlan) -> int:
    """Return the complete OPT-AGE-001 cohort count for one parameter plan."""

    layout = optimizer_cohort_layout(parameter_plan)
    return (
        2 * layout.model_width
        + layout.block_count * (layout.model_width + layout.intermediate_width)
        + layout.output_width
    )


def muon_cohort_ordinals(parameter_plan: OptimizerParameterPlan) -> frozenset[int]:
    """Intermediate cohorts have Muon momentum and exactly-one persisted beta products."""
    layout = optimizer_cohort_layout(parameter_plan)
    return frozenset(
        layout.model_width
        + block_number * (layout.model_width + layout.intermediate_width)
        + layout.model_width
        + neuron
        for block_number in range(layout.block_count)
        for neuron in range(layout.intermediate_width)
    )


def frozen_cohort_ordinals(
    parameter_plan: OptimizerParameterPlan, freeze_selection: FreezeSelection
) -> frozenset[int]:
    """Validate and decode one complete-cohort selection; empty means all active."""

    if type(freeze_selection) is not FreezeSelection:
        raise OptimizerError("freeze_selection must be an exact FreezeSelection")
    try:
        freeze_selection = replace(freeze_selection)
    except AttributeError as error:
        raise OptimizerError("freeze_selection must be a complete FreezeSelection") from error
    maximum = cohort_count(parameter_plan) - 1
    maximum_text = str(maximum)
    decoded: list[int] = []
    for ordinal_text in freeze_selection.update_cohort_ordinals:
        canonical = (
            type(ordinal_text) is str
            and ordinal_text != ""
            and (ordinal_text == "0" or (ordinal_text[0] != "0" and ordinal_text.isascii()))
            and ordinal_text.isdecimal()
        )
        if not canonical:
            raise OptimizerError(
                "freeze cohort ordinals must be canonical unsigned-decimal strings"
            )
        if len(ordinal_text) > len(maximum_text) or (
            len(ordinal_text) == len(maximum_text) and ordinal_text > maximum_text
        ):
            raise OptimizerError("freeze cohort ordinal must be less than the cohort count")
        decoded.append(int(ordinal_text))
    if decoded != sorted(decoded) or len(set(decoded)) != len(decoded):
        raise OptimizerError("freeze cohort ordinals must be numerically sorted and unique")
    return frozenset(decoded)


def parameter_cohort_activity(
    layout: OptimizerCohortLayout,
    spec: OptimizerParameterMetadata,
    parameter: FloatTensor,
    frozen_cohorts: frozenset[int],
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """Return each parameter element's owning cohort and active transaction mask."""

    cohort_ordinals = np.fromiter(
        (update_cohort_ordinal(layout, spec, index) for index in range(parameter.size)),
        dtype=np.int64,
        count=parameter.size,
    ).reshape(parameter.shape)
    active = (
        ~np.isin(cohort_ordinals, tuple(frozen_cohorts))
        if frozen_cohorts
        else np.ones(parameter.shape, dtype=np.bool_)
    )
    return cohort_ordinals, active


def update_cohort_ordinal(
    layout: OptimizerCohortLayout,
    spec: OptimizerParameterMetadata,
    element_number: int,
) -> int:
    """Return the unique cohort owning one validated parameter element."""

    model_width = layout.model_width
    intermediate_width = layout.intermediate_width
    block_width = model_width + intermediate_width
    blocks_end = model_width + layout.block_count * block_width
    output_base = model_width + blocks_end
    block_number = cast(int, spec.block_ordinal)
    match spec.graph_role:
        case "input_projection_weight":
            ordinal = element_number // layout.input_width
        case "block_normalization_scale":
            ordinal = model_width + block_number * block_width + element_number
        case "block_up_projection_weight" | "block_gate_projection_weight":
            ordinal = (
                model_width
                + block_number * block_width
                + model_width
                + element_number // model_width
            )
        case "block_down_projection_weight":
            ordinal = (
                model_width
                + block_number * block_width
                + model_width
                + element_number % intermediate_width
            )
        case "final_normalization_scale":
            ordinal = blocks_end + element_number
        case "output_projection_weight":
            ordinal = output_base + element_number // model_width
        case "output_projection_bias":
            ordinal = output_base + element_number
        case unreachable:
            assert_never(unreachable)
    return ordinal


def intermediate_update_cohort_ordinal(
    parameter_plan: OptimizerParameterPlan, block_number: int, intermediate_index: int
) -> int:
    """Return the cohort ordinal for one validated block-intermediate slice."""

    layout = optimizer_cohort_layout(parameter_plan)
    if type(block_number) is not int or not 0 <= block_number < layout.block_count:
        raise OptimizerError("block_number is outside the parameter plan")
    if (
        type(intermediate_index) is not int
        or not 0 <= intermediate_index < layout.intermediate_width
    ):
        raise OptimizerError("intermediate_index is outside the parameter plan")
    return (
        layout.model_width
        + block_number * (layout.model_width + layout.intermediate_width)
        + layout.model_width
        + intermediate_index
    )
