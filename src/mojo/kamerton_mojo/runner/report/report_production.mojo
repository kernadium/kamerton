"""Canonical current report production over actual native operation outputs."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _canonicalize_json_value,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerOutputPayload
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _recipe_requests_fp16,
)
from kamerton_mojo.runner.report.report_parsing import _status_for_exit
from kamerton_mojo.runner.request.request_identity import (
    _append_execution,
    _append_input,
    _append_inputs,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)


def _empty_ordinary_provenance(mut output: List[UInt8]):
    # PROTOCOL-001 report_rules: emit exactly the required fields.
    _append_ascii(
        output,
        '{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null}',
    )


def _append_success_outputs(
    mut output: List[UInt8],
    request: EngineRequest,
    outputs: List[RunnerOutputPayload],
) raises RunnerDispatchError:
    var declarations = request.expected_outputs()
    if len(outputs) != len(declarations):
        raise RunnerDispatchError.output_set_mismatch
    for index in range(len(outputs)):
        if index != 0:
            _append_ascii(output, ",")
        var declaration = outputs[index].declaration()
        var expected = declarations[index]
        if (
            declaration.name() != expected.name()
            or declaration.contract_id() != expected.contract_id()
            or declaration.media_type() != expected.media_type()
            or declaration.path() != expected.path()
        ):
            raise RunnerDispatchError.output_set_mismatch
        var bytes = outputs[index].bytes()
        var digest: String
        try:
            digest = _sha256_hex(bytes)
        except _:
            raise RunnerDispatchError.invalid_result
        _append_input(
            output,
            ArtifactReference(
                declaration.name(),
                declaration.contract_id(),
                declaration.media_type(),
                declaration.path(),
                String(len(bytes)),
                digest,
            ),
        )


def _append_success_capabilities(
    mut output: List[UInt8], capabilities: Optional[RunnerJsonValue]
) raises RunnerDispatchError:
    if not capabilities:
        _append_ascii(output, "null")
        return
    var bytes: List[UInt8]
    try:
        bytes = _canonicalize_json_value(capabilities.value())
    except _:
        raise RunnerDispatchError.invalid_result
    if len(bytes) == 0 or bytes[0] != 123:
        raise RunnerDispatchError.invalid_result
    for byte in bytes:
        output.append(byte)


def _append_success_provenance(
    mut output: List[UInt8], provenance: Optional[RunnerJsonValue]
) raises RunnerDispatchError:
    if provenance:
        var bytes: List[UInt8]
        try:
            bytes = _canonicalize_json_value(provenance.value())
        except _:
            raise RunnerDispatchError.invalid_result
        for byte in bytes:
            output.append(byte)
    else:
        _empty_ordinary_provenance(output)


def _finish_report_envelope(
    var output: List[UInt8],
    request: EngineRequest,
    request_sha256: String,
    status: String,
) -> List[UInt8]:
    _append_ascii(output, ',"refusal":null,"request_id":')
    _append_json_string(output, request.request_id())
    _append_ascii(output, ',"request_sha256":')
    _append_json_string(output, request_sha256)
    _append_ascii(output, ',"requested_execution":')
    _append_execution(output, request.requested_execution())
    _append_ascii(output, ',"resolved_execution":')
    _append_execution(output, request.requested_execution())
    _append_ascii(output, ',"status":')
    _append_json_string(output, status)
    _append_ascii(output, ',"verb":')
    _append_json_string(output, request.verb())
    _append_ascii(output, "}")
    return output^


def encode_success_report(
    request: EngineRequest,
    request_sha256: String,
    outputs: List[RunnerOutputPayload],
    provenance: Optional[RunnerJsonValue] = Optional[RunnerJsonValue](),
    capabilities: Optional[RunnerJsonValue] = Optional[RunnerJsonValue](),
) raises RunnerDispatchError -> List[UInt8]:
    """Bind exact bytes in declared order; operation adapters own nonempty provenance facts."""
    if not _is_lowercase_sha256(request_sha256):
        raise RunnerDispatchError.invalid_result
    var declarations = request.expected_outputs()
    if capabilities:
        if (
            request.verb() != "capabilities"
            or len(declarations) != 1
            or declarations[0].name() != "capability_evidence"
        ):
            raise RunnerDispatchError.invalid_result
    elif request.verb() == "capabilities":
        raise RunnerDispatchError.invalid_result
    if not provenance:
        if (
            request.verb() != "init"
            and request.verb() != "forward"
            and request.verb() != "capabilities"
        ):
            raise RunnerDispatchError.invalid_result
        for declaration in declarations:
            if declaration.name() == "activation_cache":
                raise RunnerDispatchError.invalid_result
    var output = List[UInt8]()
    _append_ascii(output, '{"capabilities":')
    _append_success_capabilities(output, capabilities)
    _append_ascii(
        output,
        ',"contract_id":"kamerton:engine_protocol:1.0","error":null,"exit_code":0,"inputs":',
    )
    _append_inputs(output, request.inputs())
    _append_ascii(output, ',"outputs":[')
    _append_success_outputs(output, request, outputs)
    _append_ascii(output, '],"provenance":')
    _append_success_provenance(output, provenance)
    return _finish_report_envelope(output^, request, request_sha256, "success")


def encode_failure_report(
    request: EngineRequest, request_sha256: String, failure: OperationFailure
) raises RunnerDispatchError -> List[UInt8]:
    """Current attempted-request failure with no artifacts or invented capability predicate."""
    var code = failure.exit_code()
    if code < 1 or code > 4 or not _is_lowercase_sha256(request_sha256):
        raise RunnerDispatchError.invalid_result
    var output = List[UInt8]()
    _append_ascii(
        output,
        '{"capabilities":null,"contract_id":"kamerton:engine_protocol:1.0","error":{"message":',
    )
    _append_json_string(output, failure.message())
    if failure.is_unimplemented():
        if code != 1:
            raise RunnerDispatchError.invalid_result
        _append_ascii(output, ',"reached_route":')
        _append_json_string(
            output,
            request.requested_execution().route().engine_id()
            + "."
            + request.verb(),
        )
    _append_ascii(output, ',"reason_code":')
    var reason = _status_for_exit(code)
    if failure.is_unimplemented():
        reason = "operation_not_implemented"
    elif code == 2 and _recipe_requests_fp16(request):
        reason = "fp16_not_in_training_recipe"
    _append_json_string(
        output,
        reason,
    )
    _append_ascii(output, '},"exit_code":')
    _append_ascii(output, String(code))
    _append_ascii(output, ',"inputs":')
    _append_inputs(output, request.inputs())
    _append_ascii(output, ',"outputs":[],"provenance":')
    _empty_ordinary_provenance(output)
    return _finish_report_envelope(
        output^, request, request_sha256, _status_for_exit(code)
    )
