"""Thin runner-owned validation and atomic-adoption composition for neuron reset."""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Protocol, final, runtime_checkable

from ...errors import CanonicalReferenceError
from ...optimizer.neuron_reset.neuron_reset import NeuronResetResult


@runtime_checkable
class NeuronResetDiagnosticsValidatorPort(Protocol):
    """Validate one complete read-only neuron reset candidate without adopting it."""

    def validate_neuron_reset_candidate(self, candidate: NeuronResetResult) -> None:
        """Return exact None on success or raise without mutating adoption state."""
        ...


@runtime_checkable
class NeuronResetCandidateAdopterPort(Protocol):
    """Atomically adopt one already validated complete neuron reset candidate."""

    def adopt_neuron_reset_candidate(self, candidate: NeuronResetResult) -> None:
        """Return exact None after one atomic adoption or raise without partial adoption."""
        ...


@final
@dataclass(frozen=True, slots=True, kw_only=True)
class NeuronResetAdoptionPorts:
    """Name diagnostics validation and candidate-adoption authorities."""

    diagnostics_validator: NeuronResetDiagnosticsValidatorPort
    candidate_adopter: NeuronResetCandidateAdopterPort


def _validate_neuron_reset_adoption_ports(
    ports: NeuronResetAdoptionPorts,
) -> NeuronResetAdoptionPorts:
    """Authenticate both runner-owned consumer seams before candidate construction."""

    if type(ports) is not NeuronResetAdoptionPorts:
        raise CanonicalReferenceError("ports must be exact NeuronResetAdoptionPorts")
    try:
        ports = replace(ports)
    except AttributeError as error:
        raise CanonicalReferenceError(
            "ports must be a complete NeuronResetAdoptionPorts"
        ) from error
    if not isinstance(ports.diagnostics_validator, NeuronResetDiagnosticsValidatorPort):
        raise CanonicalReferenceError(
            "diagnostics_validator must implement its exact consumer port"
        )
    if not isinstance(ports.candidate_adopter, NeuronResetCandidateAdopterPort):
        raise CanonicalReferenceError("candidate_adopter must implement its exact consumer port")
    return ports


def _require_complete_neuron_reset_candidate(candidate: object) -> NeuronResetResult:
    if type(candidate) is not NeuronResetResult:
        raise CanonicalReferenceError("candidate must be an exact NeuronResetResult")
    try:
        replace(candidate)
    except AttributeError as error:
        raise CanonicalReferenceError("candidate must be a complete NeuronResetResult") from error
    return candidate


def validate_and_adopt_neuron_reset_candidate(
    candidate: NeuronResetResult, ports: NeuronResetAdoptionPorts
) -> NeuronResetResult:
    """Validate once, adopt once, and return the same complete read-only candidate."""

    candidate = _require_complete_neuron_reset_candidate(candidate)
    ports = _validate_neuron_reset_adoption_ports(ports)
    validate: Callable[[NeuronResetResult], object] = (
        ports.diagnostics_validator.validate_neuron_reset_candidate
    )
    validation_result = validate(candidate)
    if validation_result is not None:
        raise CanonicalReferenceError("diagnostics validator must return exact None")
    adopt: Callable[[NeuronResetResult], object] = (
        ports.candidate_adopter.adopt_neuron_reset_candidate
    )
    adoption_result = adopt(candidate)
    if adoption_result is not None:
        raise CanonicalReferenceError("candidate adopter must return exact None")
    return candidate


__all__ = [
    "NeuronResetAdoptionPorts",
    "NeuronResetCandidateAdopterPort",
    "NeuronResetDiagnosticsValidatorPort",
    "validate_and_adopt_neuron_reset_candidate",
]
