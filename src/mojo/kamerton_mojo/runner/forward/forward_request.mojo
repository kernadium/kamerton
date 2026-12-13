"""Current ordinary forward role closure and configuration joins."""

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.runner.forward.forward_sequence_request import (
    is_forward_sequence,
    admit_forward_sequence,
)


struct ForwardAdmission(Movable):
    var configuration: ConfigurationRecord
    var has_loss: Bool
    var has_cache: Bool
    var has_parameter_report: Bool
    var sequence_count: Int
    var sequence_input_count: Int

    def __init__(
        out self,
        var configuration: ConfigurationRecord,
        has_loss: Bool,
        has_cache: Bool,
        has_parameter_report: Bool,
    ):
        self.configuration = configuration^
        self.has_loss = has_loss
        self.has_cache = has_cache
        self.has_parameter_report = has_parameter_report
        self.sequence_count = 0
        self.sequence_input_count = 0


@fieldwise_init
struct _ForwardInputClosure(ImplicitlyCopyable):
    var target: Bool
    var producer: Bool


@fieldwise_init
struct _ForwardOutputClosure(ImplicitlyCopyable):
    var output: Bool
    var loss: Bool
    var cache: Bool


def _admit_forward_inputs(
    request: EngineRequest,
) raises OperationFailure -> _ForwardInputClosure:
    var input = False
    var parameters = False
    var target = False
    var producer = False
    var reset = False
    var inputs = request.inputs()
    for artifact in inputs:
        var name = artifact.name()
        var tensor = name == "parameters" or name == "input" or name == "target"
        if (
            not tensor
            and name != "parameter_state_report"
            and name != "last_reset_event"
        ):
            raise _usage("unknown_forward_input_role")
        var contract = (
            "kamerton:tensorpack:1.0" if tensor else "kamerton:engine_protocol:1.0"
        )
        var media = (
            "application/vnd.kamerton.tensorpack.v1" if tensor else "application/json"
        )
        if artifact.contract_id() != contract or artifact.media_type() != media:
            raise _usage("forward_input_contract_or_media_mismatch")
        input = input or name == "input"
        parameters = parameters or name == "parameters"
        target = target or name == "target"
        producer = producer or name == "parameter_state_report"
        reset = reset or name == "last_reset_event"
    if not input or not parameters or reset and not producer:
        raise _usage("forward_input_closure_mismatch")
    return _ForwardInputClosure(target, producer)


def _admit_forward_outputs(
    request: EngineRequest,
) raises OperationFailure -> _ForwardOutputClosure:
    var output = False
    var loss = False
    var cache = False
    var outputs = request.expected_outputs()
    for artifact in outputs:
        var name = artifact.name()
        if name != "output" and name != "loss" and name != "activation_cache":
            raise _usage("unknown_forward_output_role")
        if (
            artifact.contract_id() != "kamerton:tensorpack:1.0"
            or artifact.media_type() != "application/vnd.kamerton.tensorpack.v1"
        ):
            raise _usage("forward_output_contract_or_media_mismatch")
        output = output or name == "output"
        loss = loss or name == "loss"
        cache = cache or name == "activation_cache"
    return _ForwardOutputClosure(output, loss, cache)


def admit_forward(
    request: EngineRequest,
) raises OperationFailure -> ForwardAdmission:
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except _:
        raise _usage("invalid_forward_configuration")
    if not configuration.has_workload_configuration():
        raise _usage("forward_workload_required")
    if is_forward_sequence(request):
        var input_count = admit_forward_sequence(request, configuration)
        var producer = False
        for reference in request.inputs():
            producer = producer or reference.name() == "parameter_state_report"
        var admission = ForwardAdmission(configuration^, False, False, producer)
        admission.sequence_input_count = input_count
        return admission^
    var inputs = _admit_forward_inputs(request)
    var outputs = _admit_forward_outputs(request)
    var configured_loss: Bool
    try:
        configured_loss = (
            configuration.workload_configuration().has_loss_identity()
        )
    except _:
        raise _usage("forward_workload_required")
    if (
        not outputs.output
        or inputs.target != outputs.loss
        or configured_loss != outputs.loss
    ):
        raise _usage("forward_target_loss_configuration_join_mismatch")
    return ForwardAdmission(
        configuration^, outputs.loss, outputs.cache, inputs.producer
    )
