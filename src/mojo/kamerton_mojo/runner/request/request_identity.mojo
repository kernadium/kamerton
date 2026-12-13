"""Canonical identity and reauthentication for one parsed runner request."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
    _append_json_string,
    _canonicalize_json_value,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.request.request_parsing import parse_request
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
)


def _append_name(mut output: List[UInt8], name: String):
    _append_json_string(output, name)
    output.append(UInt8(ord(":")))


def _append_named_string(mut output: List[UInt8], name: String, value: String):
    _append_name(output, name)
    _append_json_string(output, value)


def _append_execution(mut output: List[UInt8], execution: RequestedExecution):
    var route = execution.route()
    output.append(UInt8(ord("{")))
    _append_named_string(
        output, "accumulation_dtype", execution.accumulation_dtype()
    )
    _append_ascii(output, ",")
    _append_named_string(output, "backend_id", route.backend_id())
    _append_ascii(output, ",")
    _append_named_string(output, "compute_dtype", execution.compute_dtype())
    _append_ascii(output, ",")
    _append_named_string(output, "configuration_id", route.configuration_id())
    _append_ascii(output, ",")
    _append_named_string(output, "device_id", route.device_id())
    _append_ascii(output, ",")
    _append_named_string(output, "engine_id", route.engine_id())
    _append_ascii(output, ",")
    _append_named_string(output, "master_dtype", execution.master_dtype())
    _append_ascii(output, ",")
    _append_named_string(
        output,
        "materialization_permission",
        execution.materialization_permission(),
    )
    _append_ascii(output, ",")
    _append_named_string(output, "provider_id", route.provider_id())
    _append_ascii(output, ",")
    _append_named_string(output, "storage_dtype", execution.storage_dtype())
    _append_ascii(output, ",")
    _append_named_string(output, "target_id", route.target_id())
    output.append(UInt8(ord("}")))


def _append_input(mut output: List[UInt8], value: ArtifactReference):
    output.append(UInt8(ord("{")))
    _append_named_string(output, "byte_count", value.byte_count())
    _append_ascii(output, ",")
    _append_named_string(output, "contract_id", value.contract_id())
    _append_ascii(output, ",")
    _append_named_string(output, "media_type", value.media_type())
    _append_ascii(output, ",")
    _append_named_string(output, "name", value.name())
    _append_ascii(output, ",")
    _append_named_string(output, "path", value.path())
    _append_ascii(output, ",")
    _append_named_string(output, "sha256", value.sha256())
    output.append(UInt8(ord("}")))


def _append_output(mut output: List[UInt8], value: OutputDeclaration):
    output.append(UInt8(ord("{")))
    _append_named_string(output, "contract_id", value.contract_id())
    _append_ascii(output, ",")
    _append_named_string(output, "media_type", value.media_type())
    _append_ascii(output, ",")
    _append_named_string(output, "name", value.name())
    _append_ascii(output, ",")
    _append_named_string(output, "path", value.path())
    output.append(UInt8(ord("}")))


def _append_inputs(mut output: List[UInt8], values: List[ArtifactReference]):
    output.append(UInt8(ord("[")))
    for index in range(len(values)):
        if index != 0:
            _append_ascii(output, ",")
        _append_input(output, values[index])
    output.append(UInt8(ord("]")))


def _append_outputs(mut output: List[UInt8], values: List[OutputDeclaration]):
    output.append(UInt8(ord("[")))
    for index in range(len(values)):
        if index != 0:
            _append_ascii(output, ",")
        _append_output(output, values[index])
    output.append(UInt8(ord("]")))


def _canonical_request_bytes(
    request: EngineRequest,
) raises RunnerDispatchError -> List[UInt8]:
    """Serialize the closed request while sharing config's exact number route."""
    var configuration: List[UInt8]
    try:
        configuration = _canonicalize_json_value(request.configuration())
    except _:
        raise RunnerDispatchError.invalid_request
    var output = List[UInt8]()
    output.append(UInt8(ord("{")))
    _append_name(output, "allow_substitution")
    _append_ascii(output, "true" if request.allow_substitution() else "false")
    _append_ascii(output, ",")
    _append_name(output, "configuration")
    for byte in configuration:
        output.append(byte)
    _append_ascii(output, ",")
    _append_named_string(output, "contract_id", request.contract_id())
    _append_ascii(output, ",")
    _append_name(output, "expected_outputs")
    _append_outputs(output, request.expected_outputs())
    _append_ascii(output, ",")
    _append_name(output, "inputs")
    _append_inputs(output, request.inputs())
    _append_ascii(output, ",")
    _append_named_string(output, "output_directory", request.output_directory())
    _append_ascii(output, ",")
    _append_named_string(output, "request_id", request.request_id())
    _append_ascii(output, ",")
    _append_name(output, "requested_execution")
    _append_execution(output, request.requested_execution())
    _append_ascii(output, ",")
    _append_named_string(output, "verb", request.verb())
    output.append(UInt8(ord("}")))
    return output^


struct AuthenticatedRunnerRequestIdentity(Movable):
    """Fresh identity recovered from immutable parser-owned source bytes."""

    var _canonical_bytes: List[UInt8]
    var _sha256: String

    def __init__(out self, var canonical_bytes: List[UInt8], sha256: String):
        self._canonical_bytes = canonical_bytes^
        self._sha256 = sha256

    def canonical_bytes(self) -> List[UInt8]:
        return self._canonical_bytes.copy()

    def sha256(self) -> String:
        return self._sha256


def _authenticate_request_identity(
    request: EngineRequest,
) raises RunnerDispatchError -> AuthenticatedRunnerRequestIdentity:
    """Reparse source bytes and reject any post-parse DTO mutation."""
    var source = request._source_snapshot()
    var reparsed: EngineRequest
    try:
        reparsed = parse_request(source)
    except _:
        raise RunnerDispatchError.invalid_request
    var current = _canonical_request_bytes(request)
    var original = _canonical_request_bytes(reparsed)
    if current != original:
        raise RunnerDispatchError.invalid_request
    var digest: String
    try:
        digest = _sha256_hex(original)
    except _:
        raise RunnerDispatchError.invalid_request
    return AuthenticatedRunnerRequestIdentity(original^, digest)
