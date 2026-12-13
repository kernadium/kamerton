"""Current ordinary backward role closure and configuration joins."""

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.types import EngineRequest


@fieldwise_init
struct BackwardAdmission(Movable):
    var configuration: ConfigurationRecord
    var has_parameter_report: Bool
    var has_diagnostic: Bool
    var from_cache: Bool


@fieldwise_init
struct _BackwardInputClosure(ImplicitlyCopyable):
    var producer: Bool
    var selection: Bool


def _admit_backward_inputs(
    request: EngineRequest,
    from_cache: Bool,
) raises OperationFailure -> _BackwardInputClosure:
    var parameters = False
    var input = False
    var target = False
    var producer = False
    var reset = False
    var selection = False
    var cache = False
    var cache_report = False
    var inputs = request.inputs()
    for artifact in inputs:
        var name = artifact.name()
        var tensor = (
            name == "parameters"
            or name == "target"
            or name == ("activation_cache" if from_cache else "input")
        )
        if (
            not tensor
            and not (
                not from_cache
                and (
                    name == "parameter_state_report"
                    or name == "last_reset_event"
                )
            )
            and not (from_cache and name == "activation_cache_report")
            and name != "diagnostic_capture_selection"
        ):
            raise _usage("unknown_backward_input_role")
        if artifact.contract_id() != (
            "kamerton:tensorpack:1.0" if tensor else "kamerton:engine_protocol:1.0"
        ) or artifact.media_type() != (
            "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
        ):
            raise _usage("backward_input_contract_or_media_mismatch")
        parameters = parameters or name == "parameters"
        input = input or name == "input"
        target = target or name == "target"
        producer = producer or name == "parameter_state_report"
        reset = reset or name == "last_reset_event"
        selection = selection or name == "diagnostic_capture_selection"
        cache = cache or name == "activation_cache"
        cache_report = cache_report or name == "activation_cache_report"
    if (
        not parameters
        or not target
        or (not cache or not cache_report if from_cache else not input)
        or reset
        and not producer
    ):
        raise _usage("backward_input_closure_mismatch")
    return _BackwardInputClosure(producer, selection)


def _admit_backward_outputs(
    request: EngineRequest,
    selection: Bool,
) raises OperationFailure -> Bool:
    var backward_output = False
    var gradient = False
    var diagnostic = False
    var outputs = request.expected_outputs()
    for artifact in outputs:
        var name = artifact.name()
        if (
            name != "backward_output"
            and name != "gradient_snapshot"
            and name != "diagnostic_capture"
        ):
            raise _usage("unknown_backward_output_role")
        if (
            artifact.contract_id() != "kamerton:tensorpack:1.0"
            or artifact.media_type() != "application/vnd.kamerton.tensorpack.v1"
        ):
            raise _usage("backward_output_contract_or_media_mismatch")
        backward_output = backward_output or name == "backward_output"
        gradient = gradient or name == "gradient_snapshot"
        diagnostic = diagnostic or name == "diagnostic_capture"
    if not backward_output or not gradient or selection != diagnostic:
        raise _usage("backward_output_or_diagnostic_closure_mismatch")
    return diagnostic


def admit_backward(
    request: EngineRequest,
) raises OperationFailure -> BackwardAdmission:
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_backward_configuration")
    var has_loss: Bool
    try:
        has_loss = configuration.workload_configuration().has_loss_identity()
    except _:
        raise _usage("backward_workload_and_loss_required")
    if not has_loss:
        raise _usage("backward_loss_required")
    var from_cache = request.verb() == "backward-from-cache"
    if request.verb() != "backward" and not from_cache:
        raise _usage("backward_verb_required")
    var inputs = _admit_backward_inputs(request, from_cache)
    var diagnostic = _admit_backward_outputs(request, inputs.selection)
    return BackwardAdmission(
        configuration^, inputs.producer, diagnostic, from_cache
    )
