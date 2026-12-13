"""Saved completed-reset snapshot checks shared by python_triton/python_jax, not an evaluator.

Engine adapters retain exact nominal snapshot classes, plan admission, finite-value
interpretation and typed refusal identities. This fixed binding record is internal
source wiring for the two existing checks; it is not a parser or extension registry.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_python_shared.configuration.metadata import ParameterDescriptor

_BINARY32_REPRESENTATION = "binary32"
_BLOCKWISE_Q8_BLOCK_SIZE = 256  # contract: OPT-STATE-001 256-value q8 block; not a hardware value.
_RULE_PREFIX = "diagnostics.completed_reset."


class _Binary32Payload(Protocol):
    @property
    def bits(self) -> tuple[int, ...]: ...


class _MomentSnapshot(Protocol):
    @property
    def representation_id(self) -> str: ...

    @property
    def binary32(self) -> _Binary32Payload | None: ...

    @property
    def codes(self) -> object | None: ...

    @property
    def scales(self) -> _Binary32Payload | None: ...


class _ParameterSnapshot(Protocol):
    @property
    def canonical_name(self) -> str: ...

    @property
    def dimensions(self) -> tuple[int, ...]: ...

    @property
    def parameter(self) -> _Binary32Payload: ...

    @property
    def first_moment(self) -> _MomentSnapshot: ...

    @property
    def second_moment(self) -> _MomentSnapshot: ...


@dataclass(frozen=True, slots=True)
class ResetSnapshotValidation:
    parameter_type: type[object]
    moment_type: type[object]
    require_binary32_payload: Callable[[object, int, str, str], None]
    require_byte_payload: Callable[[object, int, str, str], None]
    require_finite: Callable[..., None]
    expected_representation: Callable[..., str]
    failure: Callable[[str, str], BaseException]


def require_moment_snapshot(
    value: object,
    expected: str,
    dimensions: tuple[int, int, str],
    validation: ResetSnapshotValidation,
) -> None:
    element_count, scale_count, role = dimensions
    if type(value) is not validation.moment_type:
        raise validation.failure(
            _RULE_PREFIX + "snapshot_representation",
            f"the {role} optimizer moment representation is not admitted",
        )
    moment = cast(_MomentSnapshot, value)
    if moment.representation_id != expected:
        raise validation.failure(
            _RULE_PREFIX + "snapshot_representation",
            f"the {role} optimizer moment representation is not admitted",
        )
    if expected == _BINARY32_REPRESENTATION:
        if moment.binary32 is None or moment.codes is not None or moment.scales is not None:
            raise validation.failure(
                _RULE_PREFIX + "snapshot_representation",
                f"the {role} binary32 moment schema is incomplete",
            )
        validation.require_binary32_payload(
            moment.binary32, element_count, f"{role} moment", _RULE_PREFIX + "snapshot_payload"
        )
        return
    if moment.binary32 is not None or moment.codes is None or moment.scales is None:
        raise validation.failure(
            _RULE_PREFIX + "snapshot_representation",
            f"the {role} blockwise-q8 moment schema is incomplete",
        )
    validation.require_byte_payload(
        moment.codes, element_count, f"{role} moment code", _RULE_PREFIX + "snapshot_payload"
    )
    validation.require_binary32_payload(
        moment.scales, scale_count, f"{role} moment scale", _RULE_PREFIX + "snapshot_payload"
    )
    validation.require_finite(moment.scales.bits, nonnegative=True, role="moment scale")


def require_parameter_snapshot(
    value: object,
    descriptor: ParameterDescriptor,
    optimizer_variant_id: str,
    role: str,
    validation: ResetSnapshotValidation,
) -> None:
    if type(value) is not validation.parameter_type:
        raise validation.failure(
            _RULE_PREFIX + "snapshot_inventory",
            f"the {role} snapshot inventory disagrees with the graph plan",
        )
    snapshot = cast(_ParameterSnapshot, value)
    if (
        snapshot.canonical_name != descriptor.name.canonical_name
        or snapshot.dimensions != descriptor.shape.dimensions
    ):
        raise validation.failure(
            _RULE_PREFIX + "snapshot_inventory",
            f"the {role} snapshot inventory disagrees with the graph plan",
        )
    element_count = descriptor.shape.checked_element_count
    validation.require_binary32_payload(
        snapshot.parameter, element_count, f"{role} parameter", _RULE_PREFIX + "snapshot_payload"
    )
    validation.require_finite(snapshot.parameter.bits, nonnegative=False, role="parameter")
    representation = validation.expected_representation(optimizer_variant_id, descriptor)
    scale_count = (element_count + _BLOCKWISE_Q8_BLOCK_SIZE - 1) // _BLOCKWISE_Q8_BLOCK_SIZE
    require_moment_snapshot(
        snapshot.first_moment, representation, (element_count, scale_count, role), validation
    )
    require_moment_snapshot(
        snapshot.second_moment, representation, (element_count, scale_count, role), validation
    )
    if representation == _BINARY32_REPRESENTATION:
        first = snapshot.first_moment.binary32
        second = snapshot.second_moment.binary32
        if first is None or second is None:
            raise validation.failure(
                _RULE_PREFIX + "snapshot_representation",
                f"the {role} binary32 moment schema is incomplete",
            )
        validation.require_finite(first.bits, nonnegative=False, role="first moment")
        validation.require_finite(second.bits, nonnegative=True, role="second moment")
