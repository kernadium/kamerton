"""python_triton-owned PRNG-001 rematerialization of one reset neuron's three weight slices.

Explicit neuron reset (working agreement section 6; PRNG-001 explicit_neuron_reset; OPT-AGE-001
neuron_reset_transaction) reinitializes the complete up_projection row, gate_projection row and
down_projection column of one block-intermediate coordinate. GRAPH-001 bias_policy places no bias
on any block projection, so the related-bias set of this reset is empty.

Values consume the one prospective numeric family leaf's saved initialization math: role ordinals,
ordinal and H_FANIN+D1 binary32 scale bits, the exactly rounded product round32(normal * scale)
and the same nonfinite refusal. Only the normal sampler's stream and counter differ: they come
from the explicit_neuron_reset address with the selected element's unchanged row-major index.
The result is host little-endian binary32 bytes; placement and device writes stay with the
optimizer reset transition, as initialization's host payloads stay with its device upload.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, Never, final

from kamerton_python_shared.initialization.values import (
    HostMaterializationError,
    HostNonFiniteError,
    HostPlanError,
    HostResetCoordinate,
    HostResetParameter,
    HostResetSchedule,
    materialize_planned_reset_parameters,
    plan_host_reset_parameters,
)
from kamerton_python_shared.random_number_generation import (
    RandomInputError,
    ResetAddressError,
    ResetAddressErrorCode,
)

from kamerton_triton.configuration import (
    ConfigurationError,
    ModelConfiguration,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_triton.random_number_generation.neuron_reset_sampler import (
    NeuronResetNormalSampler,
)

from ..errors import ParameterInitializationError, ParameterInitializationErrorCode

_MAXIMUM_UNSIGNED_64: Final = (1 << 64) - 1
type ResetSliceAxis = Literal[0, 1]


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetCoordinate:
    """Name one selected block-intermediate slice and its authenticated next generation."""

    block_number: int
    intermediate_index: int
    neuron_reset_generation: int


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetDrawSchedule:
    """Carry one selected slice's PRNG-001 draw coordinates in model-index order."""

    parameter_name: str
    axis: ResetSliceAxis
    random_matrix_ordinal: int
    scale_bits: int
    block_counters: range


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetSlicePlan:
    """Bind one admitted coordinate to its three complete draw schedules."""

    coordinate: NeuronResetCoordinate
    up_projection_row: NeuronResetDrawSchedule
    gate_projection_row: NeuronResetDrawSchedule
    down_projection_column: NeuronResetDrawSchedule


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetSliceMaterial:
    """Retain one slice's host little-endian binary32 payloads before any placement."""

    plan: NeuronResetSlicePlan
    up_projection_row: bytes
    gate_projection_row: bytes
    down_projection_column: bytes


def _refuse(code: ParameterInitializationErrorCode, message: str) -> Never:
    raise ParameterInitializationError(code, message)


def _parameter_plan(model: ModelConfiguration) -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model)
    except ConfigurationError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.INVALID_CONFIGURATION,
            "reset materialization requires an exact admitted ModelConfiguration",
        ) from error


def _is_index(value: object, extent: int) -> bool:
    return type(value) is int and 0 <= value < extent


def _checked_coordinate(model: ModelConfiguration, coordinate: object) -> NeuronResetCoordinate:
    if type(coordinate) is not NeuronResetCoordinate:
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "reset coordinate must be an exact NeuronResetCoordinate",
        )
    if not _is_index(coordinate.block_number, model.block_count) or not _is_index(
        coordinate.intermediate_index, model.intermediate_width
    ):
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "reset coordinate is outside the GRAPH-001 block-intermediate inventory",
        )
    return coordinate


def _family_coordinate(coordinate: NeuronResetCoordinate) -> HostResetCoordinate:
    return HostResetCoordinate(
        coordinate.block_number, coordinate.intermediate_index, coordinate.neuron_reset_generation
    )


def _schedules(
    model: ModelConfiguration, coordinates: tuple[NeuronResetCoordinate, ...]
) -> tuple[tuple[HostResetSchedule, ...], ...]:
    plan = _parameter_plan(model)
    checked = tuple(_checked_coordinate(model, coordinate) for coordinate in coordinates)
    try:
        return plan_host_reset_parameters(
            model, plan, tuple(_family_coordinate(coordinate) for coordinate in checked)
        )
    except (ResetAddressError, RandomInputError) as error:
        code = (
            ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT
            if isinstance(error, ResetAddressError)
            and error.code is ResetAddressErrorCode.GENERATION_OUT_OF_RANGE
            else ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED
        )
        label = error.code.value if isinstance(error, ResetAddressError) else str(error)
        raise ParameterInitializationError(
            code, f"reset draw address refused before sampling: {label}"
        ) from error
    except HostPlanError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.PLAN_MISMATCH, str(error)
        ) from error
    except OverflowError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.EXTENT_UNREPRESENTABLE,
            "one fp32 reset slice is not representable on this target",
        ) from error


def _draw_schedule(schedule: HostResetSchedule) -> NeuronResetDrawSchedule:
    return NeuronResetDrawSchedule(
        parameter_name=schedule.descriptor.name.canonical_name,
        axis=schedule.axis,
        random_matrix_ordinal=schedule.ordinal,
        scale_bits=schedule.scale_bits,
        block_counters=schedule.counters,
    )


def _slice_plan(
    coordinate: NeuronResetCoordinate, schedules: tuple[HostResetSchedule, ...]
) -> NeuronResetSlicePlan:
    up, gate, down = (_draw_schedule(schedule) for schedule in schedules)
    return NeuronResetSlicePlan(
        coordinate=coordinate,
        up_projection_row=up,
        gate_projection_row=gate,
        down_projection_column=down,
    )


def plan_neuron_reset_slice(
    model: ModelConfiguration,
    coordinate: NeuronResetCoordinate,
) -> NeuronResetSlicePlan:
    """Project the family-owned admitted schedules into python_triton's existing engine record."""
    return _slice_plan(coordinate, _schedules(model, (coordinate,))[0])


def _admitted_sampler() -> NeuronResetNormalSampler:
    try:
        return NeuronResetNormalSampler()
    except (RuntimeError, ValueError) as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
            f"strict normal sampler admission failed: {error}",
        ) from error


def _slice_material(
    coordinate: NeuronResetCoordinate, material: tuple[HostResetParameter, ...]
) -> NeuronResetSliceMaterial:
    up, gate, down = material
    return NeuronResetSliceMaterial(
        plan=_slice_plan(coordinate, tuple(item.schedule for item in material)),
        up_projection_row=up.payload_bytes,
        gate_projection_row=gate.payload_bytes,
        down_projection_column=down.payload_bytes,
    )


def materialize_neuron_reset_weights(
    model: ModelConfiguration,
    parameter_seed: int,
    coordinates: tuple[NeuronResetCoordinate, ...],
) -> tuple[NeuronResetSliceMaterial, ...]:
    """Admit every selected slice first, then sample all of them; never return partial material."""

    if type(parameter_seed) is not int or not 0 <= parameter_seed <= _MAXIMUM_UNSIGNED_64:
        _refuse(
            ParameterInitializationErrorCode.INVALID_INITIALIZATION_INPUT,
            "parameter_seed must be an unsigned 64-bit integer",
        )
    if type(coordinates) is not tuple or not coordinates:
        _refuse(
            ParameterInitializationErrorCode.PLAN_MISMATCH,
            "reset coordinates must be a nonempty tuple",
        )
    schedules = _schedules(model, coordinates)
    sampler = _admitted_sampler()
    try:
        materials = materialize_planned_reset_parameters(
            schedules, parameter_seed, sample_bits=sampler.sample_bits
        )
    except HostNonFiniteError as error:
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.NONFINITE_VALUE, str(error)
        ) from error
    except HostMaterializationError as error:
        if isinstance(error.cause, MemoryError):
            raise ParameterInitializationError(
                ParameterInitializationErrorCode.ALLOCATION_FAILED,
                "host reset slice allocation failed",
            ) from error
        raise ParameterInitializationError(
            ParameterInitializationErrorCode.RANDOM_GENERATION_FAILED,
            f"{error.parameter_name} reset sampling failed: {error.cause}",
        ) from error
    return tuple(
        _slice_material(coordinate, material)
        for coordinate, material in zip(coordinates, materials, strict=True)
    )


__all__ = [
    "NeuronResetCoordinate",
    "NeuronResetDrawSchedule",
    "NeuronResetSliceMaterial",
    "NeuronResetSlicePlan",
    "materialize_neuron_reset_weights",
    "plan_neuron_reset_slice",
]
