"""Side-effect-free advisory planning for explicit neuron resets."""

from __future__ import annotations

import hmac
from collections.abc import Callable, Set
from dataclasses import dataclass
from typing import Protocol

from .contracts import (
    DiagnosticInspection,
    DiagnosticLevel,
    DiagnosticMetric,
    require_sha256,
)
from .errors import DiagnosticError
from .identities import inspection_identity
from .registry import DIAGNOSTIC_FIELD_REGISTRY_VERSION


def require_neuron_coordinate(block_number: int, intermediate_index: int) -> None:
    """The one exact non-bool, nonnegative coordinate admission rule."""

    if (
        type(block_number) is not int
        or type(intermediate_index) is not int
        or block_number < 0
        or intermediate_index < 0
    ):
        raise DiagnosticError("diagnostic reset coordinates must be nonnegative integers")


class _InspectedSubject[Level](Protocol):
    @property
    def level(self) -> Level: ...

    @property
    def primary_ordinal(self) -> int: ...

    @property
    def member_ordinal(self) -> int | None: ...


class _InspectedMetric[Level](Protocol):
    @property
    def subject_id(self) -> _InspectedSubject[Level]: ...


def inspected_neuron_coordinates[Level, Coordinate](
    metrics: tuple[_InspectedMetric[Level], ...],
    per_neuron: Level,
    construct_coordinate: Callable[[int, int], Coordinate],
) -> frozenset[Coordinate]:
    """Project only inspected coordinates; native report authentication stays at admission."""

    return frozenset(
        construct_coordinate(metric.subject_id.primary_ordinal, metric.subject_id.member_ordinal)
        for metric in metrics
        if metric.subject_id.level is per_neuron and metric.subject_id.member_ordinal is not None
    )


@dataclass(frozen=True, slots=True, order=True)
class DiagnosticNeuronCoordinate:
    """One GRAPH-001 block-intermediate coordinate."""

    block_number: int
    intermediate_index: int

    def __post_init__(self) -> None:
        require_neuron_coordinate(self.block_number, self.intermediate_index)


class DiagnosticResetPolicy(Protocol):
    """Caller-owned policy; diagnostics supplies no hidden score threshold."""

    @property
    def policy_identity_sha256(self) -> str: ...

    def select(
        self,
        inspection: DiagnosticInspection,
    ) -> tuple[DiagnosticNeuronCoordinate, ...]: ...


@dataclass(frozen=True, slots=True)
class DiagnosticResetPlanRequest:
    """One authenticated inspection and an explicit caller policy."""

    inspection: DiagnosticInspection
    policy: DiagnosticResetPolicy


@dataclass(frozen=True, slots=True)
class DiagnosticResetPlan:
    """Immutable advisory selections; a runner owns any reset transaction."""

    configuration_sha256: str
    inspection_identity_sha256: str
    policy_identity_sha256: str
    selections: tuple[DiagnosticNeuronCoordinate, ...]
    advisory_only: bool = True

    def __post_init__(self) -> None:
        require_sha256(self.configuration_sha256, "diagnostic reset-plan configuration")
        require_sha256(self.inspection_identity_sha256, "diagnostic reset-plan inspection")
        require_sha256(self.policy_identity_sha256, "diagnostic reset policy")
        require_reset_plan_selections(self.selections, DiagnosticNeuronCoordinate)
        if self.selections != tuple(sorted(self.selections)) or len(set(self.selections)) != len(
            self.selections
        ):
            raise DiagnosticError("diagnostic reset selections must be sorted and unique")
        if self.advisory_only is not True:
            raise DiagnosticError("diagnostic reset plan must remain advisory")


def _available_coordinates(
    inspection: DiagnosticInspection,
) -> frozenset[DiagnosticNeuronCoordinate]:
    if type(inspection.metrics) is not tuple or any(
        type(metric) is not DiagnosticMetric for metric in inspection.metrics
    ):
        raise DiagnosticError("diagnostic reset planning requires exact inspection metrics")
    return inspected_neuron_coordinates(
        inspection.metrics, DiagnosticLevel.PER_NEURON, DiagnosticNeuronCoordinate
    )


def _authenticate_inspection(
    inspection: DiagnosticInspection,
) -> tuple[str, str, frozenset[DiagnosticNeuronCoordinate]]:
    if inspection.registry_version != DIAGNOSTIC_FIELD_REGISTRY_VERSION:
        raise DiagnosticError("diagnostic reset planning requires the current field registry")
    configuration_sha256 = require_sha256(
        inspection.configuration_sha256,
        "diagnostic reset-plan configuration",
    )
    snapshot_sha256 = require_sha256(
        inspection.snapshot_identity_sha256,
        "diagnostic reset-plan snapshot",
    )
    claimed_sha256 = require_sha256(
        inspection.inspection_identity_sha256,
        "diagnostic reset-plan inspection",
    )
    available = _available_coordinates(inspection)
    try:
        authenticated_sha256 = inspection_identity(
            inspection.registry_version,
            configuration_sha256,
            snapshot_sha256,
            inspection.metrics,
        )
    except (AttributeError, TypeError, UnicodeError) as error:
        raise DiagnosticError(
            "diagnostic reset planning received a malformed inspection"
        ) from error
    if not hmac.compare_digest(claimed_sha256, authenticated_sha256):
        raise DiagnosticError(
            "diagnostic reset-plan inspection identity does not match its metrics"
        )
    return configuration_sha256, claimed_sha256, available


def propose_reset_plan(request: DiagnosticResetPlanRequest) -> DiagnosticResetPlan:
    """Validate, order, and bind policy output without executing a reset."""

    if type(request) is not DiagnosticResetPlanRequest:
        raise DiagnosticError("diagnostics.propose_reset_plan requires an exact request")
    if type(request.inspection) is not DiagnosticInspection:
        raise DiagnosticError("diagnostic reset planning requires an exact inspection")
    configuration_sha256, inspection_sha256, available = _authenticate_inspection(
        request.inspection
    )
    try:
        policy_identity = require_sha256(
            request.policy.policy_identity_sha256,
            "diagnostic reset policy",
        )
        proposed = request.policy.select(request.inspection)
    except DiagnosticError:
        raise
    except (AttributeError, TypeError, ValueError) as error:
        raise DiagnosticError("diagnostic reset policy could not produce selections") from error
    selections = select_reset_coordinates(proposed, available, DiagnosticNeuronCoordinate)
    return DiagnosticResetPlan(
        configuration_sha256,
        inspection_sha256,
        policy_identity,
        selections,
    )


class _ResetCoordinate(Protocol):
    @property
    def block_number(self) -> int: ...

    @property
    def intermediate_index(self) -> int: ...


def select_reset_coordinates[Coordinate: _ResetCoordinate](
    proposed: tuple[Coordinate, ...],
    available: Set[Coordinate],
    coordinate_type: type[Coordinate],
) -> tuple[Coordinate, ...]:
    """Admit and order the policy's exact nominal coordinates, never choose them."""

    if type(proposed) is not tuple:
        raise DiagnosticError("diagnostic reset policy must return an immutable tuple")
    if len(proposed) > len(available):
        raise DiagnosticError("diagnostic reset policy returned too many selections")
    if any(type(coordinate) is not coordinate_type for coordinate in proposed):
        raise DiagnosticError("diagnostic reset policy returned an invalid coordinate")
    if len(set(proposed)) != len(proposed) or any(item not in available for item in proposed):
        raise DiagnosticError("diagnostic reset selections must be unique inspected neurons")
    return tuple(sorted(proposed, key=lambda item: (item.block_number, item.intermediate_index)))


def require_reset_plan_selections[Coordinate](
    selections: tuple[Coordinate, ...],
    coordinate_type: type[Coordinate],
) -> None:
    """Share only the pre-existing exact coordinate requirements."""

    if type(selections) is not tuple or any(
        type(value) is not coordinate_type for value in selections
    ):
        raise DiagnosticError("diagnostic reset selections must be exact coordinates")
