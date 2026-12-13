"""Prospective Triton/python_jax numeric family owner; protected designation/activation is pending.

One saved initialization/reset materialization mechanism, outside canonical and outside the
determinism leaf. Engines own authenticated configuration, refusal policy and device placement.
"""

import hashlib
import struct
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Literal

import numpy as np
from kamerton_canonical.configuration import (
    AuthenticatedInitializationInput,
    InitializationInputError,
)
from kamerton_python_shared import random_number_generation
from kamerton_python_shared.configuration.metadata import ModelDimensions, ParameterDescriptor
from kamerton_python_shared.initialization import normal_arrays
from numpy.typing import NDArray

_FP32_EXPONENT_MASK = 0x7F80_0000
_MAXIMUM_UNSIGNED_64 = 0xFFFF_FFFF_FFFF_FFFF


def require_initialization_seed(
    workload: object | None,
    initialization_input: object,
    configuration_refusal: Callable[[str], Exception],
    input_refusal: Callable[[str], Exception],
) -> int:
    """Admit null workload and the exact authenticated input before any parameter sampling."""

    if workload is not None:
        raise configuration_refusal("engine.initialize requires null workload_configuration")
    try:
        if type(initialization_input) is not AuthenticatedInitializationInput:
            raise InitializationInputError("initialization input must be authenticated")
        return initialization_input.parameter_seed
    except (AttributeError, InitializationInputError) as error:
        raise input_refusal(
            "engine.initialize could not authenticate the initialization input"
        ) from error


class HostPlanError(ValueError):
    """A descriptor does not match the retained parameter role."""


class HostNonFiniteError(ValueError):
    """The retained product produced nonfinite storage bits."""


class HostMaterializationError(RuntimeError):
    """Retain the parameter location and cause for each engine's own refusal policy."""

    def __init__(self, parameter_name: str, cause: Exception) -> None:
        self.parameter_name = parameter_name
        self.cause = cause
        super().__init__(str(cause))


@dataclass(frozen=True, slots=True)
class HostParameter:
    """One ordered authenticated descriptor paired with privately generated fp32 bytes."""

    descriptor: ParameterDescriptor
    payload_bytes: bytes


def _matrix_ordinal(descriptor: ParameterDescriptor, block_count: int) -> int:
    match descriptor.graph_role:
        case "input_projection_weight":
            return 0
        case "output_projection_weight":
            return 1 + 3 * block_count
        case "block_up_projection_weight":
            offset = 1
        case "block_gate_projection_weight":
            offset = 2
        case "block_down_projection_weight":
            offset = 3
        case _:
            raise HostPlanError(f"{descriptor.name.canonical_name} is not a random matrix")
    if descriptor.block_ordinal is None:
        raise HostPlanError(f"{descriptor.name.canonical_name} lacks its block ordinal")
    return offset + 3 * descriptor.block_ordinal


def _scale_bits(model: ModelDimensions, descriptor: ParameterDescriptor) -> int:
    match descriptor.graph_role:
        case "input_projection_weight":
            return random_number_generation.stable_inverse_square_root_bits(model.input_width)
        case (
            "block_up_projection_weight"
            | "block_gate_projection_weight"
            | "output_projection_weight"
        ):
            return random_number_generation.stable_inverse_square_root_bits(model.model_width)
        case "block_down_projection_weight":
            fan_in = random_number_generation.stable_inverse_square_root_bits(
                model.intermediate_width
            )
            depth = random_number_generation.stable_inverse_square_root_bits(model.block_count)
            return random_number_generation.multiply_binary32_bits(fan_in, depth)
        case _:
            raise HostPlanError(f"{descriptor.name.canonical_name} has no random-matrix scale")


type _MatrixValues = Callable[[int, int, int, int], NDArray[np.uint32]]
"""(parameter_seed, random-matrix ordinal, element count, scale bits) to scaled binary32 bits."""


def _host_parameter(
    model: ModelDimensions,
    descriptor: ParameterDescriptor,
    matrix_values: _MatrixValues,
    parameter_seed: int,
) -> HostParameter:
    count = descriptor.shape.checked_element_count
    if descriptor.kind == "matrix_weight":
        ordinal = _matrix_ordinal(descriptor, model.block_count)
        value_bits = matrix_values(parameter_seed, ordinal, count, _scale_bits(model, descriptor))
        if np.any(value_bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK):
            raise HostNonFiniteError(
                f"{descriptor.name.canonical_name} produced a nonfinite fp32 value"
            )
        return HostParameter(descriptor, value_bits.astype("<u4").tobytes())
    if descriptor.kind == "normalization_scale":
        return HostParameter(descriptor, (0x3F80_0000).to_bytes(4, "little") * count)
    if descriptor.kind == "bias":
        return HostParameter(descriptor, bytes(count * 4))
    raise HostPlanError(f"{descriptor.name.canonical_name} has an unknown parameter kind")


def _sampled_matrix_values(
    sample_bits: Callable[[int, int, int], int],
    parameter_seed: int,
    ordinal: int,
    count: int,
    scale_bits: int,
) -> NDArray[np.uint32]:
    """Retained scalar path: one doorway normal and one exact reference product per element."""
    values = np.empty(count, dtype=np.uint32)
    for element_index in range(count):
        normal_bits = sample_bits(parameter_seed, ordinal, element_index)
        values[element_index] = random_number_generation.multiply_binary32_bits(
            normal_bits, scale_bits
        )
    return values


def _vectorized_matrix_values(
    normal_math: random_number_generation.CanonicalNormalMath,
    parameter_seed: int,
    ordinal: int,
    count: int,
    scale_bits: int,
) -> NDArray[np.uint32]:
    """The family's whole-matrix mechanism; byte-identical to the retained scalar path."""
    normal_bits = normal_arrays.matrix_normal_bits(parameter_seed, ordinal, count, normal_math)
    return normal_arrays.scaled_binary32_bits(normal_bits, scale_bits)


def _parameter_candidate(
    model: ModelDimensions,
    descriptor: ParameterDescriptor,
    matrix_values: _MatrixValues,
    parameter_seed: int,
) -> HostParameter:
    try:
        return _host_parameter(model, descriptor, matrix_values, parameter_seed)
    except HostPlanError, HostNonFiniteError:
        raise
    except (MemoryError, RuntimeError, ValueError) as error:
        raise HostMaterializationError(descriptor.name.canonical_name, error) from error


def materialize_host_parameters(
    model: ModelDimensions,
    plan: Sequence[ParameterDescriptor],
    parameter_seed: int,
    *,
    sample_bits: Callable[[int, int, int], int] | None = None,
    typed_failures: bool = False,
) -> tuple[HostParameter, ...]:
    """Generate the complete ordered candidate with the family's whole-matrix mechanism.

    A caller's scalar sampler selects the retained per-element doorway path instead. A caller
    sampler or typed_failures wraps sampling failures in HostMaterializationError.
    """
    wrapped = sample_bits is not None or typed_failures
    candidate = _parameter_candidate if wrapped else _host_parameter
    matrix_values: _MatrixValues
    if sample_bits is None:
        normal_math = random_number_generation.CanonicalNormalMath()
        matrix_values = partial(_vectorized_matrix_values, normal_math)
    else:
        matrix_values = partial(_sampled_matrix_values, sample_bits)
    return tuple(candidate(model, descriptor, matrix_values, parameter_seed) for descriptor in plan)


def parameter_fingerprint(parameters: tuple[HostParameter, ...]) -> str:
    """Hash the same ordered name, shape and little-endian fp32 bytes as retained python_triton."""

    digest = hashlib.sha256()
    for parameter in parameters:
        descriptor = parameter.descriptor
        digest.update(descriptor.name.canonical_name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(
            ",".join(str(dimension) for dimension in descriptor.shape.dimensions).encode("ascii")
        )
        digest.update(b"\0")
        digest.update(parameter.payload_bytes)
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class HostResetCoordinate:
    """One explicit PRNG-001 reset coordinate and its next generation."""

    block_number: int
    intermediate_index: int
    neuron_reset_generation: int


@dataclass(frozen=True, slots=True)
class HostResetSchedule:
    """One complete selected slice's admitted row-major draw schedule."""

    descriptor: ParameterDescriptor
    axis: Literal[0, 1]
    fixed_index: int
    generation: int
    ordinal: int
    scale_bits: int
    counters: range


@dataclass(frozen=True, slots=True)
class HostResetParameter:
    """One admitted selected slice and its privately generated little-endian fp32 bytes."""

    schedule: HostResetSchedule
    payload_bytes: bytes


def _reset_schedule(
    model: ModelDimensions,
    plan: Sequence[ParameterDescriptor],
    coordinate: HostResetCoordinate,
    role_entry: tuple[str, int, Literal[0, 1]],
) -> HostResetSchedule:
    role, offset, axis = role_entry
    descriptor = plan[1 + 4 * coordinate.block_number + offset]
    if descriptor.graph_role != role or descriptor.block_ordinal != coordinate.block_number:
        raise HostPlanError("reset descriptor differs from its GRAPH-001 role and block")
    row_count, column_count = descriptor.shape.dimensions
    index = coordinate.intermediate_index
    counters = reset_slice_counters(
        axis=axis, fixed_index=index, row_count=row_count, column_count=column_count
    )
    if len(counters) > sys.maxsize // 4:
        raise OverflowError("reset slice is not representable on this target")
    ordinal = _matrix_ordinal(descriptor, model.block_count)
    # The first/last counters and attempts admit the complete bounded address rectangle.
    for counter, attempt in ((counters[0], 0), (counters[-1], 255)):
        random_number_generation.explicit_neuron_reset_address(
            neuron_reset_generation=coordinate.neuron_reset_generation,
            random_matrix_ordinal=ordinal,
            element_index=counter,
            sampler_attempt=attempt,
        )
    return HostResetSchedule(
        descriptor,
        axis,
        index,
        coordinate.neuron_reset_generation,
        ordinal,
        _scale_bits(model, descriptor),
        counters,
    )


def _slice_index(value: object, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise random_number_generation.ResetAddressError(
            random_number_generation.ResetAddressErrorCode.SLICE_OUT_OF_RANGE,
            "slice is outside its GRAPH-001 matrix",
        )
    return value


def reset_slice_counters(
    *,
    axis: Literal[0, 1],
    fixed_index: int,
    row_count: int,
    column_count: int,
) -> range:
    """Preserve complete row-major slice admission and order in the family owner."""
    checked_axis = _slice_index(axis, 0, 1)
    rows = _slice_index(row_count, 1, (1 << 31) - 1)
    columns = _slice_index(column_count, 1, (1 << 31) - 1)
    index = _slice_index(fixed_index, 0, (rows if checked_axis == 0 else columns) - 1)
    return (
        range(index * columns, (index + 1) * columns)
        if checked_axis == 0
        else range(index, rows * columns, columns)
    )


def _reset_payload(
    schedule: HostResetSchedule,
    parameter_seed: int,
    sample_bits: Callable[[int, int, int, int], int],
) -> HostResetParameter:
    payload = bytearray(len(schedule.counters) * 4)
    for position, counter in enumerate(schedule.counters):
        normal_bits = sample_bits(parameter_seed, schedule.generation, schedule.ordinal, counter)
        bits = random_number_generation.multiply_binary32_bits(normal_bits, schedule.scale_bits)
        if bits & _FP32_EXPONENT_MASK == _FP32_EXPONENT_MASK:
            raise HostNonFiniteError("reset material produced a nonfinite fp32 value")
        struct.pack_into("<I", payload, position * 4, bits)
    return HostResetParameter(schedule, bytes(payload))


def _reset_candidate(
    schedule: HostResetSchedule,
    parameter_seed: int,
    sample_bits: Callable[[int, int, int, int], int],
) -> HostResetParameter:
    try:
        return _reset_payload(schedule, parameter_seed, sample_bits)
    except HostNonFiniteError:
        raise
    except (MemoryError, RuntimeError, ValueError) as error:
        raise HostMaterializationError(schedule.descriptor.name.canonical_name, error) from error


def plan_host_reset_parameters(
    model: ModelDimensions,
    plan: Sequence[ParameterDescriptor],
    coordinates: tuple[HostResetCoordinate, ...],
) -> tuple[tuple[HostResetSchedule, ...], ...]:
    """Admit every selected role/address before any normal sampling or storage allocation."""
    if type(coordinates) is not tuple or not coordinates:
        raise HostPlanError("reset coordinates must be a nonempty tuple")
    schedules: list[tuple[HostResetSchedule, ...]] = []
    roles: tuple[tuple[str, int, Literal[0, 1]], ...] = (
        ("block_up_projection_weight", 1, 0),
        ("block_gate_projection_weight", 2, 0),
        ("block_down_projection_weight", 3, 1),
    )
    for coordinate in coordinates:
        if (
            type(coordinate) is not HostResetCoordinate
            or type(coordinate.block_number) is not int
            or not 0 <= coordinate.block_number < model.block_count
            or type(coordinate.intermediate_index) is not int
            or not 0 <= coordinate.intermediate_index < model.intermediate_width
        ):
            raise ValueError("reset coordinate is outside the GRAPH-001 inventory")
        schedules.append(tuple(_reset_schedule(model, plan, coordinate, role) for role in roles))
    return tuple(schedules)


def _reset_normal_bits(
    normal_math: random_number_generation.CanonicalNormalMath,
    key: int,
    generation: int,
    ordinal: int,
    element: int,
) -> int:
    return random_number_generation.binary32_bits(
        random_number_generation.explicit_neuron_reset_normal_conversion(
            key=key,
            neuron_reset_generation=generation,
            random_matrix_ordinal=ordinal,
            element_index=element,
            normal_math=normal_math,
        )
    )


def materialize_planned_reset_parameters(
    schedules: tuple[tuple[HostResetSchedule, ...], ...],
    parameter_seed: int,
    *,
    sample_bits: Callable[[int, int, int, int], int] | None = None,
) -> tuple[tuple[HostResetParameter, ...], ...]:
    """Materialize only schedules returned by plan_host_reset_parameters; no device writes."""
    candidate = _reset_payload if sample_bits is None else _reset_candidate
    if sample_bits is None:
        normal_math = random_number_generation.CanonicalNormalMath()
        sample_bits = partial(_reset_normal_bits, normal_math)
    return tuple(
        tuple(candidate(schedule, parameter_seed, sample_bits) for schedule in selected)
        for selected in schedules
    )


def materialize_host_reset_parameters(
    model: ModelDimensions,
    plan: Sequence[ParameterDescriptor],
    parameter_seed: int,
    coordinates: tuple[HostResetCoordinate, ...],
) -> tuple[tuple[HostResetParameter, ...], ...]:
    """Retain the saved complete-action admission and exact reset-storage bytes."""
    if type(parameter_seed) is not int or not 0 <= parameter_seed <= _MAXIMUM_UNSIGNED_64:
        raise ValueError("reset parameter_seed must be an unsigned 64-bit integer")
    schedules = plan_host_reset_parameters(model, plan, coordinates)
    return materialize_planned_reset_parameters(schedules, parameter_seed)


__all__ = [
    "HostMaterializationError",
    "HostNonFiniteError",
    "HostParameter",
    "HostPlanError",
    "HostResetCoordinate",
    "HostResetParameter",
    "HostResetSchedule",
    "materialize_host_parameters",
    "materialize_host_reset_parameters",
    "materialize_planned_reset_parameters",
    "parameter_fingerprint",
    "plan_host_reset_parameters",
    "reset_slice_counters",
]
