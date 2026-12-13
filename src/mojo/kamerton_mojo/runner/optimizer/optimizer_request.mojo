"""Closed current apply-optimizer roles; its existing gradient report supplies parameter authority."""

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.train.training_request import (
    require_named_inputs,
    require_training_checkpoint_outputs,
    require_training_input,
    training_configuration,
)
from kamerton_mojo.runner.types import EngineRequest


def _require_optimizer_request_inputs(
    request: EngineRequest,
) raises OperationFailure:
    require_named_inputs(
        request.inputs(),
        [
            "parameters",
            "optimizer_state",
            "optimizer_state_tensorpack",
            "neuron_reset_ledger",
            "initialization_record",
            "gradient_snapshot",
            "gradient_snapshot_report",
            "freeze_selection",
        ],
        "missing_apply_optimizer_input:",
    )
    for reference in request.inputs():
        var name = reference.name()
        if name == "gradient_snapshot":
            require_training_input(
                "parameters", reference.contract_id(), reference.media_type()
            )
        elif name == "gradient_snapshot_report":
            require_training_input(
                "parameter_state_report",
                reference.contract_id(),
                reference.media_type(),
            )
        elif (
            name == "parameters"
            or name == "optimizer_state"
            or name == "optimizer_state_tensorpack"
            or name == "neuron_reset_ledger"
            or name == "initialization_record"
            or name == "freeze_selection"
            or name == "last_reset_event"
        ):
            require_training_input(
                name, reference.contract_id(), reference.media_type()
            )
        else:
            raise _usage("unknown_apply_optimizer_input_role")


def admit_optimizer_request(
    request: EngineRequest,
) raises OperationFailure -> ConfigurationRecord:
    if request.verb() != "apply-optimizer":
        raise _usage("apply_optimizer_verb_required")
    var configuration = training_configuration(request)
    _require_optimizer_request_inputs(request)
    require_training_checkpoint_outputs(
        request,
        "apply_optimizer_requires_four_outputs",
        "missing_apply_optimizer_output:",
    )
    return configuration^
