"""Shared fixtures and consumer-owned test ports for runner dispatch."""

from std.collections import List
from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.dispatch.dispatch import dispatch
from kamerton_mojo.runner.dispatch.dispatch_types import (
    _admit_runner_execution_result,
    DispatchRoute,
    RunnerCapabilityAuthority,
    RunnerDispatchExecutor,
    RunnerDispatchRequest,
    RunnerExecutionResult,
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.ordered_batch import RunnerSingleRequestResult
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.request.request_semantics import _route_for_verb
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
    RunnerJsonValue,
)
from tests.byte_support import _bytes
from tests.runner.runner_artifact_writer_support import _TestWriter


comptime _SUCCESS = UInt8(0)
comptime _BAD_REPORT_DIGEST = UInt8(1)
comptime _CAPABILITY_REFUSAL = UInt8(2)
comptime _BAD_OUTPUT_SET = UInt8(3)
comptime _NONCANONICAL_REPORT = UInt8(4)
comptime _NOT_IMPLEMENTED = UInt8(5)
comptime _BAD_REACHED_ROUTE = UInt8(6)
# Independent SHA-256 of the current compact sorted-key forward-request fixture.
comptime _EXPECTED_REQUEST_SHA256 = (
    "e2d5f69cfc8fc9e2d8b624823d2e3ca51a74c4a378675a142540ee9b6a7d410d"
)


def _execution() -> String:
    return (
        '{"accumulation_dtype":"fp32","backend_id":"host",'
        + '"compute_dtype":"fp32","configuration_id":"fp32",'
        + '"device_id":"cpu_0","engine_id":"mojo_cpu",'
        + '"master_dtype":"fp32",'
        + '"materialization_permission":"forbid","provider_id":"mojo",'
        + '"storage_dtype":"fp32","target_id":"x86_64"}'
    )


def _output_declaration() -> String:
    return (
        '{"contract_id":"kamerton:test_result:1.0",'
        + '"media_type":"application/octet-stream","name":"result",'
        + '"path":"outputs/result.bin"}'
    )


def _forward_request() -> String:
    return (
        '{"verb":"forward","requested_execution":'
        + _execution()
        + ',"request_id":"dispatch-1","output_directory":"outputs",'
        + '"inputs":[],"expected_outputs":['
        + _output_declaration()
        + '],"contract_id":"kamerton:engine_protocol:1.0",'
        + '"configuration":{"z":1.2500,"a":"value"},'
        + '"allow_substitution":false}'
    )


def _input_reference(digest: String) -> String:
    return (
        '{"byte_count":"4","contract_id":"kamerton:test_input:1.0",'
        + '"media_type":"application/octet-stream","name":"input",'
        + '"path":"input.bin","sha256":"'
        + digest
        + '"}'
    )


def _request_with_input(digest: String) -> String:
    return (
        '{"allow_substitution":false,"configuration":{},'
        + '"contract_id":"kamerton:engine_protocol:1.0",'
        + '"expected_outputs":[],"inputs":['
        + _input_reference(digest)
        + '],"output_directory":"outputs","request_id":"dispatch-input",'
        + '"requested_execution":'
        + _execution()
        + ',"verb":"forward"}'
    )


def _report_output(digest: String) -> String:
    return (
        '{"byte_count":"6","contract_id":"kamerton:test_result:1.0",'
        + '"media_type":"application/octet-stream","name":"result",'
        + '"path":"outputs/result.bin","sha256":"'
        + digest
        + '"}'
    )


def _success_report(request_sha256: String, output_digest: String) -> String:
    return (
        '{"capabilities":null,"contract_id":'
        + '"kamerton:engine_protocol:1.0","error":null,"exit_code":0,'
        + '"inputs":[],"outputs":['
        + _report_output(output_digest)
        + '],"provenance":{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null},"refusal":null,"request_id":"dispatch-1",'
        + '"request_sha256":"'
        + request_sha256
        + '","requested_execution":'
        + _execution()
        + ',"resolved_execution":'
        + _execution()
        + ',"status":"success","verb":"forward"}'
    )


def _refusal_report(request_sha256: String) -> String:
    return (
        '{"capabilities":null,"contract_id":'
        + '"kamerton:engine_protocol:1.0","error":null,"exit_code":5,'
        + '"inputs":[],"outputs":[],"provenance":{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null},"refusal":'
        + '{"capability_predicate_id":"mojo_cpu.route",'
        + '"explanation":"route unavailable","predicate_value":false,'
        + '"reason_code":"unsupported_route"},"request_id":"dispatch-1",'
        + '"request_sha256":"'
        + request_sha256
        + '","requested_execution":'
        + _execution()
        + ',"resolved_execution":'
        + _execution()
        + ',"status":"capability_refused","verb":"forward"}'
    )


def _not_implemented_report(request_sha256: String, route: String) -> String:
    return (
        '{"capabilities":null,"contract_id":'
        + '"kamerton:engine_protocol:1.0","error":'
        + '{"message":"route is not implemented","reached_route":"'
        + route
        + '","reason_code":"operation_not_implemented"},"exit_code":1,'
        + '"inputs":[],"outputs":[],"provenance":{"selftest":null,"snapshots":[],"source_state_configuration_sha256":null,"train_steps":[],"update_evidence":null},"refusal":null,'
        + '"request_id":"dispatch-1","request_sha256":"'
        + request_sha256
        + '","requested_execution":'
        + _execution()
        + ',"resolved_execution":'
        + _execution()
        + ',"status":"failed","verb":"forward"}'
    )


struct _TestExecutor(Movable, RunnerDispatchExecutor):
    var _mode: UInt8
    var _calls: UInt64

    def __init__(out self, mode: UInt8 = _SUCCESS):
        self._mode = mode
        self._calls = 0

    def execute(
        mut self,
        route: DispatchRoute,
        request: EngineRequest,
        request_sha256: String,
        inputs: List[RunnerInputPayload],
    ) raises RunnerDispatchError -> RunnerExecutionResult:
        self._calls += 1
        if (
            route != DispatchRoute.forward
            or request.verb() != "forward"
            or request_sha256 != _EXPECTED_REQUEST_SHA256
        ):
            raise RunnerDispatchError.executor_contract_violation
        if len(inputs) != len(request.inputs()):
            raise RunnerDispatchError.executor_contract_violation
        var outputs = List[RunnerOutputPayload]()
        if self._mode == _CAPABILITY_REFUSAL:
            var report = _bytes(_refusal_report(request_sha256))
            return _admit_runner_execution_result(
                5, request.requested_execution(), outputs^, report^
            )
        if self._mode == _NOT_IMPLEMENTED or self._mode == _BAD_REACHED_ROUTE:
            var reached_route = (
                "wrong.forward" if self._mode
                == _BAD_REACHED_ROUTE else "mojo_cpu.forward"
            )
            var report = _bytes(
                _not_implemented_report(request_sha256, reached_route)
            )
            return _admit_runner_execution_result(
                1, request.requested_execution(), outputs^, report^
            )
        var output_bytes = _bytes("result")
        var output_digest: String
        try:
            output_digest = _sha256_hex(output_bytes)
        except _:
            raise RunnerDispatchError.executor_contract_violation
        var declaration = request.expected_outputs()[0]
        if self._mode == _BAD_OUTPUT_SET:
            declaration = OutputDeclaration(
                _name="another_result",
                _contract_id=declaration.contract_id(),
                _media_type=declaration.media_type(),
                _path=declaration.path(),
            )
        outputs.append(RunnerOutputPayload(declaration, output_bytes^))
        var report_sha = (
            "0" * 64 if self._mode == _BAD_REPORT_DIGEST else request_sha256
        )
        var report_text = _success_report(report_sha, output_digest)
        if self._mode == _NONCANONICAL_REPORT:
            report_text = " " + report_text
        var report = _bytes(report_text)
        return _admit_runner_execution_result(
            0, request.requested_execution(), outputs^, report^
        )

    def calls(self) -> UInt64:
        return self._calls


@fieldwise_init
struct _TestAuthority(ImplicitlyCopyable, RunnerCapabilityAuthority):
    var _variant: UInt8

    def authenticate_capabilities(
        self,
        requested_execution: RequestedExecution,
        capability_evidence: ArtifactReference,
        capabilities: RunnerJsonValue,
    ) raises RunnerDispatchError:
        raise RunnerDispatchError.invalid_result

    def authenticate_refusal(
        self,
        requested_execution: RequestedExecution,
        reason_code: String,
        capability_predicate_id: String,
        predicate_value: Bool,
    ) raises RunnerDispatchError:
        if (
            requested_execution.route().engine_id() != "mojo_cpu"
            or reason_code != "unsupported_route"
            or capability_predicate_id != "mojo_cpu.route"
            or predicate_value
        ):
            raise RunnerDispatchError.invalid_result


def _parse(value: String) raises -> EngineRequest:
    try:
        return parse_request(_bytes(value))
    except error:
        raise Error("unexpected_runner_parse_refusal:" + error.identifier())


def _dispatch_request(
    var request: EngineRequest, var inputs: List[RunnerInputPayload]
) -> RunnerDispatchRequest:
    return RunnerDispatchRequest(request^, inputs^, "outputs/report.json")


def _authority() -> _TestAuthority:
    return _TestAuthority(_variant=0)


def _dispatch_test(
    request: RunnerDispatchRequest,
    mut executor: _TestExecutor,
    mut writer: _TestWriter,
) raises RunnerDispatchError -> RunnerSingleRequestResult:
    return dispatch(request, executor, _authority(), writer)


def _dispatch_refusal(
    request: RunnerDispatchRequest,
    mut executor: _TestExecutor,
    mut writer: _TestWriter,
) raises -> RunnerDispatchError:
    try:
        _ = _dispatch_test(request, executor, writer)
    except error:
        return error
    raise Error("runner dispatch mutation was not refused")


def _dispatch_success(
    request: RunnerDispatchRequest,
    mut executor: _TestExecutor,
    mut writer: _TestWriter,
) raises -> RunnerSingleRequestResult:
    try:
        return _dispatch_test(request, executor, writer)
    except error:
        raise Error("unexpected_runner_dispatch_refusal:" + error.identifier())


def _route(verb: String) raises -> DispatchRoute:
    try:
        return _route_for_verb(verb)
    except error:
        raise Error("unexpected_runner_route_refusal:" + error.identifier())


def _append_output_declarations(
    mut request: EngineRequest,
    roles: List[String],
    path_prefix: String = "outputs/",
    binary_extension: String = ".stpk",
    json_extension: String = ".json",
):
    for role in roles:
        var event = role == "neuron_reset_event"
        var state = (
            role == "next_optimizer_state" or role == "next_neuron_reset_ledger"
        )
        var json = event or state
        request._expected_outputs.append(
            OutputDeclaration(
                role,
                "kamerton:engine_protocol:1.0" if event else (
                    "kamerton:optimizer_state:1.0" if state else "kamerton:tensorpack:1.0"
                ),
                "application/json" if json else "application/vnd.kamerton.tensorpack.v1",
                path_prefix
                + role
                + (json_extension if json else binary_extension),
            )
        )
