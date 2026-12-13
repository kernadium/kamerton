"""Closed initial-state ordinary train-step roles and current configuration admission."""

from dataclasses import dataclass
from pathlib import Path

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
from .._ordinary_artifacts import require_parameter_budget
from .._ordinary_errors import invalid, unsupported
from .._ordinary_publication import ForwardPublication

TRAIN_INPUT_FORMATS = {
    "parameters": TENSORPACK_FORMAT,
    "input": TENSORPACK_FORMAT,
    "target": TENSORPACK_FORMAT,
    "optimizer_state_tensorpack": TENSORPACK_FORMAT,
    "optimizer_state": OPTIMIZER_STATE_FORMAT,
    "neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
    "initialization_record": INITIALIZATION_FORMAT,
    "freeze_selection": PROTOCOL_FORMAT,
}
TRAIN_OUTPUT_FORMATS = {
    "output": TENSORPACK_FORMAT,
    "backward_output": TENSORPACK_FORMAT,
    "gradient_snapshot": TENSORPACK_FORMAT,
    "next_parameters": TENSORPACK_FORMAT,
    "next_optimizer_state_tensorpack": TENSORPACK_FORMAT,
    "next_optimizer_state": OPTIMIZER_STATE_FORMAT,
    "next_neuron_reset_ledger": OPTIMIZER_STATE_FORMAT,
}

_OUTPUT_REFUSALS = OutputRefusals(
    "train-step output contract or media type is invalid",
    "train-step destinations must be distinct",
)


@dataclass(frozen=True, slots=True)
class TrainingAdmission:
    """One admitted initial-state train-step with all seven private output destinations."""

    configuration: AdmittedConfiguration
    destinations: tuple[Path, ...]


def admit_train_step(
    request: ParsedRequest, directory: Path, publication: ForwardPublication
) -> TrainingAdmission:
    """Reject unsupported variants explicitly before artifact access or numerical work."""

    configuration = admit_state_configuration(request, "train-step")
    configuration.require_workload(loss_required=True)
    if configuration.optimizer_configuration is None:
        raise invalid("train-step requires an explicit optimizer configuration")
    require_resolved_route(request, configuration, "train-step")
    require_parameter_budget(configuration)
    _require_roles(request)
    return TrainingAdmission(
        configuration,
        pinned_destinations(
            request,
            TRAIN_OUTPUT_FORMATS,
            directory,
            publication=publication,
            refusals=_OUTPUT_REFUSALS,
        ),
    )


def _require_roles(request: ParsedRequest) -> None:
    inputs = tuple(reference.name for reference in request.inputs)
    outputs = tuple(declaration.name for declaration in request.expected_outputs)
    if len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise invalid("train-step artifact roles must be unique")
    if "diagnostic_capture_selection" in inputs or "diagnostic_capture" in outputs:
        raise unsupported("train-step.diagnostic_capture")
    allowed = {
        *TRAIN_INPUT_FORMATS,
        *(name for name in ("parameter_state_report", "last_reset_event") if name in inputs),
    }
    if set(inputs) != allowed or set(outputs) != TRAIN_OUTPUT_FORMATS.keys():
        raise invalid("train-step requires its eight inputs and seven output declarations")
