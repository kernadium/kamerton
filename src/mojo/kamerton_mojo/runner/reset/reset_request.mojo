"""Current batchless reset request grammar, checked before opening artifacts."""

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.train.training_request import (
    require_named_inputs,
    require_training_checkpoint_outputs,
    require_training_input,
)
from kamerton_mojo.runner.types import EngineRequest


def _require_reset_request_inputs(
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
            "reset_selection",
        ],
        "missing_reset_input:",
    )
    for reference in request.inputs():
        var name = reference.name()
        if name == "reset_selection":
            require_training_input(
                "freeze_selection",
                reference.contract_id(),
                reference.media_type(),
            )
        elif (
            name == "parameters"
            or name == "optimizer_state"
            or name == "optimizer_state_tensorpack"
            or name == "neuron_reset_ledger"
            or name == "initialization_record"
            or name == "parameter_state_report"
            or name == "last_reset_event"
        ):
            require_training_input(
                name, reference.contract_id(), reference.media_type()
            )
        else:
            raise _usage("unknown_reset_input_role")


def _require_reset_request_outputs(
    request: EngineRequest,
) raises OperationFailure:
    require_training_checkpoint_outputs(
        request,
        "reset_requires_five_outputs",
        "missing_reset_output:",
        include_reset_event=True,
    )


def admit_reset_request(
    request: EngineRequest,
) raises OperationFailure -> ConfigurationRecord:
    if request.verb() != "reset-neurons":
        raise _usage("reset_neurons_verb_required")
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_reset_configuration")
    if (
        not configuration.has_optimizer_configuration()
        or configuration.has_workload_configuration()
    ):
        raise _usage("reset_requires_optimizer_and_null_batchless_workload")
    _require_reset_request_inputs(request)
    _require_reset_request_outputs(request)
    return configuration^
