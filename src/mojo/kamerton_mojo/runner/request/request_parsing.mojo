"""Projection from one strict token tape into the closed request DTOs."""

from std.collections import List

from kamerton_mojo.configuration import ExecutionRoute
from kamerton_mojo.runner.errors import RunnerRequestError
from kamerton_mojo.runner.json_parser import _JsonParser
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
    RunnerJsonToken,
    RunnerJsonTokenKind,
    RunnerJsonValue,
)


comptime _MAXIMUM_REQUEST_BYTE_COUNT = 16 * 1024 * 1024


struct _TokenCursor(Movable):
    var _tokens: List[RunnerJsonToken]
    var _offset: Int

    def __init__(out self, var tokens: List[RunnerJsonToken]):
        self._tokens = tokens^
        self._offset = 0

    def at_end(self) -> Bool:
        return self._offset == len(self._tokens)

    def current_kind(self) raises RunnerRequestError -> RunnerJsonTokenKind:
        if self._offset >= len(self._tokens):
            raise RunnerRequestError.schema
        return self._tokens[self._offset].kind()

    def take_kind(
        mut self, expected: RunnerJsonTokenKind
    ) raises RunnerRequestError:
        if self.current_kind() != expected:
            raise RunnerRequestError.schema
        self._offset += 1

    def _take_lexeme(
        mut self, expected: RunnerJsonTokenKind
    ) raises RunnerRequestError -> String:
        if self.current_kind() != expected:
            raise RunnerRequestError.schema
        var result = self._tokens[self._offset].text()
        self._offset += 1
        return result^

    def take_member_name(mut self) raises RunnerRequestError -> String:
        return self._take_lexeme(RunnerJsonTokenKind.member_name)

    def take_string(mut self) raises RunnerRequestError -> String:
        return self._take_lexeme(RunnerJsonTokenKind.string)

    def take_number(mut self) raises RunnerRequestError -> String:
        return self._take_lexeme(RunnerJsonTokenKind.number)

    def take_boolean(mut self) raises RunnerRequestError -> Bool:
        var kind = self.current_kind()
        if kind == RunnerJsonTokenKind.boolean_true:
            self._offset += 1
            return True
        if kind == RunnerJsonTokenKind.boolean_false:
            self._offset += 1
            return False
        raise RunnerRequestError.schema

    def skip_value(mut self) raises RunnerRequestError:
        var kind = self.current_kind()
        if (
            kind == RunnerJsonTokenKind.string
            or kind == RunnerJsonTokenKind.number
            or kind == RunnerJsonTokenKind.boolean_true
            or kind == RunnerJsonTokenKind.boolean_false
            or kind == RunnerJsonTokenKind.null
        ):
            self._offset += 1
            return
        if kind == RunnerJsonTokenKind.array_start:
            self._offset += 1
            while self.current_kind() != RunnerJsonTokenKind.array_end:
                self.skip_value()
            self._offset += 1
            return
        if kind == RunnerJsonTokenKind.object_start:
            self._offset += 1
            while self.current_kind() != RunnerJsonTokenKind.object_end:
                _ = self.take_member_name()
                self.skip_value()
            self._offset += 1
            return
        raise RunnerRequestError.schema

    def take_json_value(mut self) raises RunnerRequestError -> RunnerJsonValue:
        var start = self._offset
        self.skip_value()
        var result = List[RunnerJsonToken](capacity=self._offset - start)
        for index in range(start, self._offset):
            result.append(self._tokens[index])
        return RunnerJsonValue(result^)


def _required(value: Optional[String]) raises RunnerRequestError -> String:
    if not value:
        raise RunnerRequestError.schema
    return value.value()


struct _ExecutionIdentityFields(Movable):
    var engine_id: Optional[String]
    var backend_id: Optional[String]
    var provider_id: Optional[String]
    var configuration_id: Optional[String]
    var target_id: Optional[String]
    var device_id: Optional[String]

    def __init__(out self):
        self.engine_id = Optional[String]()
        self.backend_id = Optional[String]()
        self.provider_id = Optional[String]()
        self.configuration_id = Optional[String]()
        self.target_id = Optional[String]()
        self.device_id = Optional[String]()

    def take_member(
        mut self, name: String, mut cursor: _TokenCursor
    ) raises RunnerRequestError -> Bool:
        if name == "engine_id":
            self.engine_id = Optional[String](cursor.take_string())
        elif name == "backend_id":
            self.backend_id = Optional[String](cursor.take_string())
        elif name == "provider_id":
            self.provider_id = Optional[String](cursor.take_string())
        elif name == "configuration_id":
            self.configuration_id = Optional[String](cursor.take_string())
        elif name == "target_id":
            self.target_id = Optional[String](cursor.take_string())
        elif name == "device_id":
            self.device_id = Optional[String](cursor.take_string())
        else:
            return False
        return True


def _parse_execution(
    mut cursor: _TokenCursor,
) raises RunnerRequestError -> RequestedExecution:
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    var identity = _ExecutionIdentityFields()
    var master_dtype = Optional[String]()
    var compute_dtype = Optional[String]()
    var accumulation_dtype = Optional[String]()
    var storage_dtype = Optional[String]()
    var materialization_permission = Optional[String]()
    while cursor.current_kind() != RunnerJsonTokenKind.object_end:
        var name = cursor.take_member_name()
        if identity.take_member(name, cursor):
            pass
        elif name == "master_dtype":
            master_dtype = Optional[String](cursor.take_string())
        elif name == "compute_dtype":
            compute_dtype = Optional[String](cursor.take_string())
        elif name == "accumulation_dtype":
            accumulation_dtype = Optional[String](cursor.take_string())
        elif name == "storage_dtype":
            storage_dtype = Optional[String](cursor.take_string())
        elif name == "materialization_permission":
            materialization_permission = Optional[String](cursor.take_string())
        else:
            raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    return RequestedExecution(
        _route=ExecutionRoute(
            _engine_id=_required(identity.engine_id),
            _backend_id=_required(identity.backend_id),
            _provider_id=_required(identity.provider_id),
            _configuration_id=_required(identity.configuration_id),
            _target_id=_required(identity.target_id),
            _device_id=_required(identity.device_id),
        ),
        _master_dtype=_required(master_dtype),
        _compute_dtype=_required(compute_dtype),
        _accumulation_dtype=_required(accumulation_dtype),
        _storage_dtype=_required(storage_dtype),
        _materialization_permission=_required(materialization_permission),
    )


struct _ArtifactDeclarationFields(Movable):
    var name: Optional[String]
    var contract_id: Optional[String]
    var media_type: Optional[String]
    var path: Optional[String]

    def __init__(out self):
        self.name = Optional[String]()
        self.contract_id = Optional[String]()
        self.media_type = Optional[String]()
        self.path = Optional[String]()

    def take_member(
        mut self, field: String, mut cursor: _TokenCursor
    ) raises RunnerRequestError -> Bool:
        if field == "name":
            self.name = Optional[String](cursor.take_string())
        elif field == "contract_id":
            self.contract_id = Optional[String](cursor.take_string())
        elif field == "media_type":
            self.media_type = Optional[String](cursor.take_string())
        elif field == "path":
            self.path = Optional[String](cursor.take_string())
        else:
            return False
        return True


def _parse_input(
    mut cursor: _TokenCursor,
) raises RunnerRequestError -> ArtifactReference:
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    var declaration = _ArtifactDeclarationFields()
    var byte_count = Optional[String]()
    var sha256 = Optional[String]()
    while cursor.current_kind() != RunnerJsonTokenKind.object_end:
        var field = cursor.take_member_name()
        if declaration.take_member(field, cursor):
            pass
        elif field == "byte_count":
            byte_count = Optional[String](cursor.take_string())
        elif field == "sha256":
            sha256 = Optional[String](cursor.take_string())
        else:
            raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    return ArtifactReference(
        _name=_required(declaration.name),
        _contract_id=_required(declaration.contract_id),
        _media_type=_required(declaration.media_type),
        _path=_required(declaration.path),
        _byte_count=_required(byte_count),
        _sha256=_required(sha256),
    )


def _parse_inputs(
    mut cursor: _TokenCursor,
) raises RunnerRequestError -> List[ArtifactReference]:
    cursor.take_kind(RunnerJsonTokenKind.array_start)
    var result = List[ArtifactReference]()
    while cursor.current_kind() != RunnerJsonTokenKind.array_end:
        result.append(_parse_input(cursor))
    cursor.take_kind(RunnerJsonTokenKind.array_end)
    return result^


def _parse_output(
    mut cursor: _TokenCursor,
) raises RunnerRequestError -> OutputDeclaration:
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    var declaration = _ArtifactDeclarationFields()
    while cursor.current_kind() != RunnerJsonTokenKind.object_end:
        var field = cursor.take_member_name()
        if not declaration.take_member(field, cursor):
            raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    return OutputDeclaration(
        _name=_required(declaration.name),
        _contract_id=_required(declaration.contract_id),
        _media_type=_required(declaration.media_type),
        _path=_required(declaration.path),
    )


def _parse_outputs(
    mut cursor: _TokenCursor,
) raises RunnerRequestError -> List[OutputDeclaration]:
    cursor.take_kind(RunnerJsonTokenKind.array_start)
    var result = List[OutputDeclaration]()
    while cursor.current_kind() != RunnerJsonTokenKind.array_end:
        result.append(_parse_output(cursor))
    cursor.take_kind(RunnerJsonTokenKind.array_end)
    return result^


struct _RequestEnvelopeIdentityFields(Movable):
    var contract_id: Optional[String]
    var request_id: Optional[String]
    var verb: Optional[String]
    var output_directory: Optional[String]

    def __init__(out self):
        self.contract_id = Optional[String]()
        self.request_id = Optional[String]()
        self.verb = Optional[String]()
        self.output_directory = Optional[String]()

    def take_member(
        mut self, name: String, mut cursor: _TokenCursor
    ) raises RunnerRequestError -> Bool:
        if name == "contract_id":
            self.contract_id = Optional[String](cursor.take_string())
        elif name == "request_id":
            self.request_id = Optional[String](cursor.take_string())
        elif name == "verb":
            self.verb = Optional[String](cursor.take_string())
        elif name == "output_directory":
            self.output_directory = Optional[String](cursor.take_string())
        else:
            return False
        return True


def _parse_envelope(
    var tokens: List[RunnerJsonToken], var source_bytes: List[UInt8]
) raises RunnerRequestError -> EngineRequest:
    var cursor = _TokenCursor(tokens^)
    cursor.take_kind(RunnerJsonTokenKind.object_start)
    var identity = _RequestEnvelopeIdentityFields()
    var requested_execution = Optional[RequestedExecution]()
    var allow_substitution = Optional[Bool]()
    var configuration = Optional[RunnerJsonValue]()
    var inputs = List[ArtifactReference]()
    var has_inputs = False
    var expected_outputs = List[OutputDeclaration]()
    var has_expected_outputs = False
    while cursor.current_kind() != RunnerJsonTokenKind.object_end:
        var field = cursor.take_member_name()
        if identity.take_member(field, cursor):
            pass
        elif field == "requested_execution":
            requested_execution = Optional[RequestedExecution](
                _parse_execution(cursor)
            )
        elif field == "allow_substitution":
            allow_substitution = Optional[Bool](cursor.take_boolean())
        elif field == "configuration":
            configuration = Optional[RunnerJsonValue](cursor.take_json_value())
        elif field == "inputs":
            inputs = _parse_inputs(cursor)
            has_inputs = True
        elif field == "expected_outputs":
            expected_outputs = _parse_outputs(cursor)
            has_expected_outputs = True
        else:
            raise RunnerRequestError.schema
    cursor.take_kind(RunnerJsonTokenKind.object_end)
    if (
        not requested_execution
        or not allow_substitution
        or not configuration
        or not has_inputs
        or not has_expected_outputs
        or not cursor.at_end()
    ):
        raise RunnerRequestError.schema
    var config = configuration.value().copy()
    return EngineRequest(
        _required(identity.contract_id),
        _required(identity.request_id),
        _required(identity.verb),
        _required(identity.output_directory),
        requested_execution.value(),
        allow_substitution.value(),
        config^,
        inputs^,
        expected_outputs^,
        source_bytes^,
    )


def parse_request(
    bytes: List[UInt8],
) raises RunnerRequestError -> EngineRequest:
    """Parse one bounded strict-JSON request without dispatching it.

    The arbitrary configuration member is parsed once into an owned token tape.
    Canonical request identity and semantic admission remain dispatch concerns.
    """
    if len(bytes) == 0 or len(bytes) > _MAXIMUM_REQUEST_BYTE_COUNT:
        raise RunnerRequestError.format
    var snapshot = bytes.copy()
    var parser = _JsonParser(snapshot)
    var tokens = parser.parse()
    return _parse_envelope(tokens^, snapshot^)
