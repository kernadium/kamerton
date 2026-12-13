"""Closed ordinary reset-neurons roles and current configuration admission.

PROTOCOL-001 phase_payload_bindings/reset-neurons: six mandatory inputs, two optional later-state
inputs and five outputs. The configuration carries model, optimizer and execution sections and no
workload (a reset has no batch). Initial and producer-authorized later state are admitted;
nonempty reset history must authenticate its exact last event before execution.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kamerton_canonical.runner.protocol.request_records import ParsedRequest
from kamerton_python_shared.runner.artifact_formats import (
    INITIALIZATION_FORMAT,
    OPTIMIZER_STATE_FORMAT,
    PROTOCOL_FORMAT,
    TENSORPACK_FORMAT,
)

from kamerton_triton.configuration import AdmittedConfiguration

from .._ordinary_admission import (
    OutputRefusals,
    admit_state_configuration,
    pinned_destinations,
    require_resolved_route,
)
from .._ordinary_artifacts import require_parameter_plan_budget
from .._ordinary_errors import invalid
from .._ordinary_publication import ForwardPublication

RESET_NEURONS_VERB: Final = "reset-neurons"
RESET_INPUT_FORMATS: Final = {
    "parameters": TENSORPACK_FORMAT,
    "optimizer_state": OPTIMIZER_STATE_FORMAT,
    "optimizer_state_tensorpack": TENSORPACK_FORMAT,
    "neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "initialization_record": INITIALIZATION_FORMAT,
    "reset_selection": PROTOCOL_FORMAT,
}
_LATER_STATE_INPUTS: Final = frozenset({"parameter_state_report", "last_reset_event"})
RESET_OUTPUT_FORMATS: Final = {
    "next_parameters": TENSORPACK_FORMAT,
    "next_optimizer_state": OPTIMIZER_STATE_FORMAT,
    "next_optimizer_state_tensorpack": TENSORPACK_FORMAT,
    "next_neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "neuron_reset_event": PROTOCOL_FORMAT,
}

_OUTPUT_REFUSALS: Final = OutputRefusals(
    "reset-neurons output contract or media type is invalid",
    "reset-neurons destinations must be distinct",
)


@dataclass(frozen=True, slots=True)
class ResetAdmission:
    """One admitted reset with all five private output destinations."""

    configuration: AdmittedConfiguration
    destinations: tuple[Path, ...]


def _require_roles(request: ParsedRequest) -> None:
    inputs = tuple(reference.name for reference in request.inputs)
    outputs = tuple(declaration.name for declaration in request.expected_outputs)
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise invalid("reset-neurons artifact roles must be unique")
    unknown = set(inputs) - RESET_INPUT_FORMATS.keys() - _LATER_STATE_INPUTS
    if unknown or set(outputs) != RESET_OUTPUT_FORMATS.keys():
        raise invalid("reset-neurons requires its registered input and five output roles")
    if not RESET_INPUT_FORMATS.keys() <= set(inputs):
        raise invalid("reset-neurons requires all six mandatory state and selection inputs")
    for reference in request.inputs:
        expected = RESET_INPUT_FORMATS.get(reference.name, PROTOCOL_FORMAT)
        if (reference.contract_id, reference.media_type) != expected:
            raise invalid("reset-neurons input contract or media type is invalid")


def admit_reset_neurons(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> ResetAdmission:
    """Reject unsupported variants explicitly before artifact access or numerical work."""

    configuration = admit_state_configuration(request, RESET_NEURONS_VERB)
    if (
        configuration.optimizer_configuration is None
        or configuration.workload_configuration is not None
    ):
        raise invalid("reset-neurons requires an optimizer configuration and has no batch")
    require_resolved_route(request, configuration, RESET_NEURONS_VERB)
    require_parameter_plan_budget(configuration)
    _require_roles(request)
    return ResetAdmission(
        configuration,
        pinned_destinations(
            request,
            RESET_OUTPUT_FORMATS,
            directory,
            publication=publication,
            refusals=_OUTPUT_REFUSALS,
        ),
    )


__all__ = [
    "RESET_INPUT_FORMATS",
    "RESET_NEURONS_VERB",
    "RESET_OUTPUT_FORMATS",
    "ResetAdmission",
    "admit_reset_neurons",
]
