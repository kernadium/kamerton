"""Authentication of one canonical PROTOCOL-001 engine report."""

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerCapabilityAuthority,
    RunnerExecutionResult,
)
from kamerton_mojo.runner.errors import (
    RunnerDispatchError,
    RunnerRequestError,
)
from kamerton_mojo.runner.operation_failure import _recipe_requests_fp16
from kamerton_mojo.runner.report.report_parsing import (
    _is_json_kind,
    _is_nonblank,
    _is_null,
    _parse_canonical_report,
    _ParsedReport,
    _status_for_exit,
)
from kamerton_mojo.runner.request.request_identity import (
    AuthenticatedRunnerRequestIdentity,
)
from kamerton_mojo.runner.request.request_parsing import _TokenCursor
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.request.request_semantics import (
    _same_execution,
    _same_reference,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)


comptime _PROTOCOL_CONTRACT_ID = "kamerton:engine_protocol:1.0"


def _authenticate_report_inputs(
    report: _ParsedReport, request: EngineRequest
) raises RunnerDispatchError:
    var expected = request.inputs()
    if len(report.inputs) != len(expected):
        raise RunnerDispatchError.invalid_result
    for index in range(len(expected)):
        if not _same_reference(report.inputs[index], expected[index]):
            raise RunnerDispatchError.invalid_result


def _output_reference(
    result: RunnerExecutionResult, index: UInt64
) raises RunnerDispatchError -> ArtifactReference:
    var output = result.output_at(index)
    var bytes = output.bytes()
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise RunnerDispatchError.invalid_result
    var declaration = output.declaration()
    return ArtifactReference(
        _name=declaration.name(),
        _contract_id=declaration.contract_id(),
        _media_type=declaration.media_type(),
        _path=declaration.path(),
        _byte_count=String(len(bytes)),
        _sha256=digest,
    )


def _authenticate_report_outputs(
    report: _ParsedReport, result: RunnerExecutionResult
) raises RunnerDispatchError:
    if UInt64(len(report.outputs)) != result.output_count():
        raise RunnerDispatchError.invalid_result
    for index in range(result.output_count()):
        if not _same_reference(
            report.outputs[Int(index)], _output_reference(result, index)
        ):
            raise RunnerDispatchError.invalid_result


def _authenticate_reached_route(
    reason: String,
    reached: Optional[String],
    request: EngineRequest,
    exit_code: Int32,
) raises RunnerDispatchError:
    var fp16 = _recipe_requests_fp16(request)
    if (reason == "fp16_not_in_training_recipe" or fp16) and (
        exit_code != 2 or not fp16 or reason != "fp16_not_in_training_recipe"
    ):
        raise RunnerDispatchError.invalid_result
    if reason == "operation_not_implemented":
        if (
            exit_code != 1
            or not reached
            or not _is_nonblank(reached.value())
            or reached.value()
            != request.requested_execution().route().engine_id()
            + "."
            + request.verb()
        ):
            raise RunnerDispatchError.invalid_result
    elif reached:
        raise RunnerDispatchError.invalid_result


def _authenticate_protocol_error(
    value: RunnerJsonValue, request: EngineRequest, exit_code: Int32
) raises RunnerDispatchError:
    var cursor = _TokenCursor(value.tokens())
    var reason = Optional[String]()
    var message = Optional[String]()
    var reached = Optional[String]()
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            if name == "message":
                message = Optional[String](cursor.take_string())
            elif name == "reached_route":
                reached = Optional[String](cursor.take_string())
            elif name == "reason_code":
                reason = Optional[String](cursor.take_string())
            else:
                raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise RunnerDispatchError.invalid_result
    if not cursor.at_end() or not reason or not message:
        raise RunnerDispatchError.invalid_result
    if not _is_nonblank(reason.value()) or not _is_nonblank(message.value()):
        raise RunnerDispatchError.invalid_result
    _authenticate_reached_route(reason.value(), reached, request, exit_code)


def _authenticate_refusal[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    value: RunnerJsonValue,
    request: EngineRequest,
    authority: CapabilityAuthority,
) raises RunnerDispatchError:
    var cursor = _TokenCursor(value.tokens())
    var reason = Optional[String]()
    var explanation = Optional[String]()
    var predicate_id = Optional[String]()
    var predicate_value = Optional[Bool]()
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            if name == "capability_predicate_id":
                predicate_id = Optional[String](cursor.take_string())
            elif name == "explanation":
                explanation = Optional[String](cursor.take_string())
            elif name == "predicate_value":
                predicate_value = Optional[Bool](cursor.take_boolean())
            elif name == "reason_code":
                reason = Optional[String](cursor.take_string())
            else:
                raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise RunnerDispatchError.invalid_result
    if (
        not cursor.at_end()
        or not reason
        or not explanation
        or not predicate_id
        or not predicate_value
        or predicate_value.value()
        or not _is_nonblank(reason.value())
        or not _is_nonblank(explanation.value())
        or not _is_nonblank(predicate_id.value())
    ):
        raise RunnerDispatchError.invalid_result
    authority.authenticate_refusal(
        request.requested_execution(),
        reason.value(),
        predicate_id.value(),
        predicate_value.value(),
    )


def _authenticate_capabilities[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    report: _ParsedReport,
    request: EngineRequest,
    authority: CapabilityAuthority,
) raises RunnerDispatchError:
    if len(report.outputs) != 1:
        raise RunnerDispatchError.invalid_result
    authority.authenticate_capabilities(
        request.requested_execution(),
        report.outputs[0],
        report.capabilities.copy(),
    )


def _authenticate_report_shape[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    report: _ParsedReport,
    request: EngineRequest,
    authority: CapabilityAuthority,
) raises RunnerDispatchError:
    _authenticate_provenance(report.provenance)
    if report.exit_code == 0:
        if not _is_null(report.refusal) or not _is_null(report.protocol_error):
            raise RunnerDispatchError.invalid_result
        if request.verb() == "capabilities":
            if not _is_json_kind(
                report.capabilities, RunnerJsonTokenKind.object_start
            ):
                raise RunnerDispatchError.invalid_result
            _authenticate_capabilities(report, request, authority)
        elif not _is_null(report.capabilities):
            raise RunnerDispatchError.invalid_result
    elif report.exit_code == 5:
        if (
            not _is_json_kind(report.refusal, RunnerJsonTokenKind.object_start)
            or not _is_null(report.protocol_error)
            or not _is_null(report.capabilities)
        ):
            raise RunnerDispatchError.invalid_result
        _authenticate_refusal(report.refusal.copy(), request, authority)
    else:
        if (
            not _is_json_kind(
                report.protocol_error, RunnerJsonTokenKind.object_start
            )
            or not _is_null(report.refusal)
            or not _is_null(report.capabilities)
        ):
            raise RunnerDispatchError.invalid_result
        _authenticate_protocol_error(
            report.protocol_error.copy(), request, report.exit_code
        )


def _take_provenance_source_identity(
    mut cursor: _TokenCursor,
) raises RunnerRequestError:
    if cursor.current_kind() == RunnerJsonTokenKind.null:
        cursor.take_kind(RunnerJsonTokenKind.null)
    elif not _is_lowercase_sha256(cursor.take_string()):
        raise RunnerRequestError.schema


def _authenticate_provenance(value: RunnerJsonValue) raises RunnerDispatchError:
    """Require the current closed five-field projection before operation-specific joins."""
    var cursor = _TokenCursor(value.tokens())
    var fields = UInt8(0)
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            if name == "snapshots" or name == "train_steps":
                var child = cursor.take_json_value()
                if not _is_json_kind(child, RunnerJsonTokenKind.array_start):
                    raise RunnerRequestError.schema
                fields |= UInt8(1) if name == "snapshots" else UInt8(2)
            elif name == "selftest" or name == "update_evidence":
                var child = cursor.take_json_value()
                if not _is_null(child) and not _is_json_kind(
                    child, RunnerJsonTokenKind.object_start
                ):
                    raise RunnerRequestError.schema
                fields |= UInt8(4) if name == "selftest" else UInt8(8)
            elif name == "source_state_configuration_sha256":
                _take_provenance_source_identity(cursor)
                fields |= UInt8(16)
            else:
                raise RunnerRequestError.schema
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise RunnerDispatchError.invalid_result
    if fields != UInt8(31) or not cursor.at_end():
        raise RunnerDispatchError.invalid_result


def _authenticate_runner_result[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    request: EngineRequest,
    identity: AuthenticatedRunnerRequestIdentity,
    result: RunnerExecutionResult,
    authority: CapabilityAuthority,
) raises RunnerDispatchError:
    """Authenticate canonical report bytes against request, result, and registry."""
    var report = _parse_canonical_report(result.report_bytes())
    if (
        report.contract_id != _PROTOCOL_CONTRACT_ID
        or report.request_id != request.request_id()
        or not _is_lowercase_sha256(report.request_sha256)
        or report.request_sha256 != identity.sha256()
        or report.verb != request.verb()
        or report.exit_code != result.exit_code()
        or report.status != _status_for_exit(report.exit_code)
        or not _same_execution(
            report.requested_execution, request.requested_execution()
        )
        or not _same_execution(
            report.resolved_execution, result.resolved_execution()
        )
        or not _same_execution(
            report.requested_execution, report.resolved_execution
        )
    ):
        raise RunnerDispatchError.invalid_result
    _authenticate_report_inputs(report, request)
    _authenticate_report_outputs(report, result)
    _authenticate_report_shape(report, request, authority)
