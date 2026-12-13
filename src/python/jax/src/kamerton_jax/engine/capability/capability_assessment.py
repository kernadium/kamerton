"""Owned device/dtype observations, not a registered capability advertisement.

Compilation and execution establish only the observed dtype and exact probe words.
Neither a successful dot nor compiler text establishes a library/matrix predicate,
strict-scalar battery, topology fact or complete build-owned selftest roster.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from kamerton_python_shared.capability.compiler_emission import EmittedCapabilityFile

from kamerton_jax.data_type import ElementDataType, TensorView

from .capability_observation import (
    CapabilityObservationOperations,
    CapabilityRuntimeDevice,
    observe_capability_target,
    require_capability_device,
)

# Capability observations cover BF16 and FP32 only.
CAPABILITY_DTYPES = (ElementDataType.BF16, ElementDataType.FP32)
_COMPILER_OPTION_PAIR_LENGTH = 2


@dataclass(frozen=True, slots=True)
class ExecutedDTypeObservation:
    """Exact outputs and compiler text from one native selected-device probe."""

    dtype: ElementDataType
    output_words: tuple[int, ...]
    compiler_text: str
    result_dtype: ElementDataType
    emitted_files: tuple[EmittedCapabilityFile, ...]
    compiler_options: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if (
            type(self.dtype) is not ElementDataType
            or self.dtype not in CAPABILITY_DTYPES
            or type(self.result_dtype) is not ElementDataType
            or self.result_dtype not in CAPABILITY_DTYPES
        ):
            raise ValueError("capability dtype observation is outside the closed denominator")
        if (
            type(self.output_words) is not tuple
            or not self.output_words
            or any(
                type(word) is not int or not 0 <= word < (1 << (8 * self.result_dtype.byte_count))
                for word in self.output_words
            )
            or type(self.compiler_text) is not str
            or not self.compiler_text
        ):
            raise ValueError("capability dtype observation has incomplete native execution bytes")
        if (
            type(self.emitted_files) is not tuple
            or not self.emitted_files
            or any(
                type(file) is not EmittedCapabilityFile
                or type(file.name) is not str
                or not file.name
                or type(file.payload) is not bytes
                or not file.payload
                for file in self.emitted_files
            )
            or len({file.name for file in self.emitted_files}) != len(self.emitted_files)
            or type(self.compiler_options) is not tuple
            or len(self.compiler_options) != 1
            or type(self.compiler_options[0]) is not tuple
            or len(self.compiler_options[0]) != _COMPILER_OPTION_PAIR_LENGTH
            or self.compiler_options[0][0] != "xla_dump_to"
            or type(self.compiler_options[0][1]) is not str
            or not self.compiler_options[0][1]
        ):
            raise ValueError("capability dtype observation has incomplete compiler-file custody")


class CapabilityStorageWitnessMismatchError(RuntimeError):
    """A completed same-device dtype probe with retained nonreproducing stored words."""

    def __init__(
        self, observation: ExecutedDTypeObservation, expected_words: tuple[int, ...]
    ) -> None:
        if type(observation) is not ExecutedDTypeObservation:
            raise ValueError("storage failure requires an exact executed observation")
        if observation.output_words == expected_words:
            raise ValueError("a reproducing storage witness cannot be classified false")
        super().__init__("dtype probe failed its exact stored-word observation")
        self.observation = observation
        self.expected_words = expected_words


class CapabilityAssessmentOperations(CapabilityObservationOperations, Protocol):
    """The adapter executes a dtype probe; the engine preserves the closed denominator."""

    def execute_dtype_probe(
        self, anchor: TensorView, dtype: ElementDataType
    ) -> ExecutedDTypeObservation: ...


class CapabilityMatrixOperations(CapabilityObservationOperations, Protocol):
    """The adapter executes an actual dtype dot; this does not identify its instruction route."""

    def execute_matrix_probe(
        self, anchor: TensorView, dtype: ElementDataType
    ) -> ExecutedDTypeObservation: ...


@dataclass(frozen=True, slots=True)
class NativeCapabilityAssessment:
    """Private observations with no inferred provider/library/matrix truth values."""

    device: CapabilityRuntimeDevice
    dtypes: tuple[ExecutedDTypeObservation, ...]

    def __post_init__(self) -> None:
        if type(self.device) is not CapabilityRuntimeDevice or (
            type(self.dtypes) is not tuple
            or any(type(value) is not ExecutedDTypeObservation for value in self.dtypes)
            or tuple(value.dtype for value in self.dtypes) != CAPABILITY_DTYPES
        ):
            raise ValueError("capability assessment differs from its complete native denominator")
        require_capability_device(self.device)


def assess_native_capabilities(
    anchor: TensorView, operations: CapabilityAssessmentOperations
) -> NativeCapabilityAssessment:
    """Observe, execute BF16/FP32, then reauthenticate the unchanged exact device.

    A failed required probe propagates: it is not a false registered predicate,
    omitted dtype, zero-filled result or partially successful public assessment.
    """
    assessment = _assess_native_operations(anchor, operations, operations.execute_dtype_probe)
    if any(value.result_dtype is not value.dtype for value in assessment.dtypes):
        raise ValueError("dtype probe returned a crossed result storage dtype")
    return assessment


def assess_native_matrix_operations(
    anchor: TensorView, operations: CapabilityMatrixOperations
) -> NativeCapabilityAssessment:
    """Retain exact own-route dot outputs/text, never infer library or matrix-core booleans."""
    assessment = _assess_native_operations(anchor, operations, operations.execute_matrix_probe)
    if any(value.result_dtype is not ElementDataType.FP32 for value in assessment.dtypes):
        raise ValueError("matrix probe did not retain FP32 result storage")
    return assessment


def _assess_native_operations(
    anchor: TensorView,
    operations: CapabilityObservationOperations,
    execute: Callable[[TensorView, ElementDataType], ExecutedDTypeObservation],
) -> NativeCapabilityAssessment:
    device = observe_capability_target(anchor, operations)
    observations = []
    for dtype in CAPABILITY_DTYPES:
        value = execute(anchor, dtype)
        if type(value) is not ExecutedDTypeObservation or value.dtype is not dtype:
            raise ValueError("capability probe returned a foreign or crossed dtype observation")
        observations.append(value)
    if observe_capability_target(anchor, operations) != device:
        raise ValueError("selected capability device changed during dtype assessment")
    return NativeCapabilityAssessment(device, tuple(observations))
