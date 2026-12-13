"""Strict canonical parsing for one closed PROTOCOL-001 report."""

from std.collections import List

from kamerton_mojo.runner.canonical_json import _canonicalize_json_value
from kamerton_mojo.runner.errors import (
    RunnerDispatchError,
    RunnerRequestError,
)
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.request.request_parsing import (
    _parse_execution,
    _parse_inputs,
    _TokenCursor,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    RequestedExecution,
    RunnerJsonToken,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)


@fieldwise_init
struct _ParsedReport(Movable):
    var contract_id: String
    var request_id: String
    var request_sha256: String
    var verb: String
    var status: String
    var exit_code: Int32
    var requested_execution: RequestedExecution
    var resolved_execution: RequestedExecution
    var inputs: List[ArtifactReference]
    var outputs: List[ArtifactReference]
    var refusal: RunnerJsonValue
    var protocol_error: RunnerJsonValue
    var capabilities: RunnerJsonValue
    var provenance: RunnerJsonValue


def _report_exit(value: String) raises RunnerDispatchError -> Int32:
    if value == "0":
        return 0
    if value == "1":
        return 1
    if value == "2":
        return 2
    if value == "3":
        return 3
    if value == "4":
        return 4
    if value == "5":
        return 5
    raise RunnerDispatchError.invalid_result


def _required_report_string(
    value: Optional[String],
) raises RunnerDispatchError -> String:
    if not value:
        raise RunnerDispatchError.invalid_result
    return value.value()


struct _ReportAccumulator(Movable):
    var contract_id: Optional[String]
    var request_id: Optional[String]
    var request_sha256: Optional[String]
    var verb: Optional[String]
    var status: Optional[String]
    var exit_lexeme: Optional[String]
    var requested_execution: Optional[RequestedExecution]
    var resolved_execution: Optional[RequestedExecution]
    var inputs: List[ArtifactReference]
    var outputs: List[ArtifactReference]
    var has_inputs: Bool
    var has_outputs: Bool
    var refusal: Optional[RunnerJsonValue]
    var protocol_error: Optional[RunnerJsonValue]
    var capabilities: Optional[RunnerJsonValue]
    var provenance: Optional[RunnerJsonValue]

    def __init__(out self):
        self.contract_id = Optional[String]()
        self.request_id = Optional[String]()
        self.request_sha256 = Optional[String]()
        self.verb = Optional[String]()
        self.status = Optional[String]()
        self.exit_lexeme = Optional[String]()
        self.requested_execution = Optional[RequestedExecution]()
        self.resolved_execution = Optional[RequestedExecution]()
        self.inputs = List[ArtifactReference]()
        self.outputs = List[ArtifactReference]()
        self.has_inputs = False
        self.has_outputs = False
        self.refusal = Optional[RunnerJsonValue]()
        self.protocol_error = Optional[RunnerJsonValue]()
        self.capabilities = Optional[RunnerJsonValue]()
        self.provenance = Optional[RunnerJsonValue]()

    def _consume_scalar(
        mut self, mut cursor: _TokenCursor, name: String
    ) raises RunnerRequestError -> Bool:
        if name == "contract_id":
            self.contract_id = Optional[String](cursor.take_string())
        elif name == "exit_code":
            self.exit_lexeme = Optional[String](cursor.take_number())
        elif name == "request_id":
            self.request_id = Optional[String](cursor.take_string())
        elif name == "request_sha256":
            self.request_sha256 = Optional[String](cursor.take_string())
        elif name == "status":
            self.status = Optional[String](cursor.take_string())
        elif name == "verb":
            self.verb = Optional[String](cursor.take_string())
        else:
            return False
        return True

    def _consume_value(
        mut self, mut cursor: _TokenCursor, name: String
    ) raises RunnerRequestError -> Bool:
        if name == "capabilities":
            self.capabilities = Optional[RunnerJsonValue](
                cursor.take_json_value()
            )
        elif name == "error":
            self.protocol_error = Optional[RunnerJsonValue](
                cursor.take_json_value()
            )
        elif name == "inputs":
            self.inputs = _parse_inputs(cursor)
            self.has_inputs = True
        elif name == "outputs":
            self.outputs = _parse_inputs(cursor)
            self.has_outputs = True
        elif name == "provenance":
            self.provenance = Optional[RunnerJsonValue](
                cursor.take_json_value()
            )
        elif name == "refusal":
            self.refusal = Optional[RunnerJsonValue](cursor.take_json_value())
        elif name == "requested_execution":
            self.requested_execution = Optional[RequestedExecution](
                _parse_execution(cursor)
            )
        elif name == "resolved_execution":
            self.resolved_execution = Optional[RequestedExecution](
                _parse_execution(cursor)
            )
        else:
            return False
        return True

    def consume(
        mut self, mut cursor: _TokenCursor, name: String
    ) raises RunnerRequestError:
        if self._consume_scalar(cursor, name):
            return
        if self._consume_value(cursor, name):
            return
        raise RunnerRequestError.schema

    def finish(self) raises RunnerDispatchError -> _ParsedReport:
        if (
            not self.exit_lexeme
            or not self.requested_execution
            or not self.resolved_execution
            or not self.refusal
            or not self.protocol_error
            or not self.capabilities
            or not self.provenance
            or not self.has_inputs
            or not self.has_outputs
        ):
            raise RunnerDispatchError.invalid_result
        return _ParsedReport(
            _required_report_string(self.contract_id),
            _required_report_string(self.request_id),
            _required_report_string(self.request_sha256),
            _required_report_string(self.verb),
            _required_report_string(self.status),
            _report_exit(self.exit_lexeme.value()),
            self.requested_execution.value(),
            self.resolved_execution.value(),
            self.inputs.copy(),
            self.outputs.copy(),
            self.refusal.value().copy(),
            self.protocol_error.value().copy(),
            self.capabilities.value().copy(),
            self.provenance.value().copy(),
        )


def _parse_report_tokens(
    var tokens: List[RunnerJsonToken],
) raises RunnerDispatchError -> _ParsedReport:
    var cursor = _TokenCursor(tokens^)
    var fields = _ReportAccumulator()
    try:
        cursor.take_kind(RunnerJsonTokenKind.object_start)
        while cursor.current_kind() != RunnerJsonTokenKind.object_end:
            var name = cursor.take_member_name()
            fields.consume(cursor, name)
        cursor.take_kind(RunnerJsonTokenKind.object_end)
    except _:
        raise RunnerDispatchError.invalid_result
    if not cursor.at_end():
        raise RunnerDispatchError.invalid_result
    return fields.finish()


def _parse_canonical_report(
    bytes: List[UInt8],
) raises RunnerDispatchError -> _ParsedReport:
    var tokens: List[RunnerJsonToken]
    var canonical: List[UInt8]
    try:
        var parser = _JsonParser(bytes)
        tokens = parser.parse()
        var value = RunnerJsonValue(tokens.copy())
        canonical = _canonicalize_json_value(value)
    except _:
        raise RunnerDispatchError.invalid_result
    if bytes != canonical:
        raise RunnerDispatchError.invalid_result
    return _parse_report_tokens(tokens^)


def _is_json_kind(value: RunnerJsonValue, kind: RunnerJsonTokenKind) -> Bool:
    var tokens = value.tokens()
    return len(tokens) != 0 and tokens[0].kind() == kind


def _is_null(value: RunnerJsonValue) -> Bool:
    var tokens = value.tokens()
    return len(tokens) == 1 and tokens[0].kind() == RunnerJsonTokenKind.null


def _is_nonblank(value: String) -> Bool:
    for byte in value.as_bytes():
        if byte != 0x20 and byte != 0x09 and byte != 0x0A and byte != 0x0D:
            return True
    return False


def _status_for_exit(exit_code: Int32) -> String:
    if exit_code == 0:
        return "success"
    if exit_code == 1:
        return "failed"
    if exit_code == 2:
        return "usage_or_configuration_error"
    if exit_code == 3:
        return "non_finite"
    if exit_code == 4:
        return "io_or_format_error"
    return "capability_refused"
