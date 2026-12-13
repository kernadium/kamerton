"""Test-only typed-error adapters; every operation uses the actual production codec.

Mojo try scopes carry one error type. Convert at the individual boundary before
composing schema fixtures and assertions, never in production admission.
"""

from kamerton_mojo.runner.capability.max_gpu_query_binding import (
    PrivateMaxGpuQueryBinding,
)
from kamerton_mojo.runner.capability.max_gpu_topology_evidence import (
    encode_private_max_gpu_complete_evidence,
)
from kamerton_mojo.runner.capability.max_gpu_capabilities_result import (
    encode_private_max_capabilities_result,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
    AuthenticatedRunnerRequestIdentity,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    field,
    text,
)
from kamerton_mojo.runner.report.report_production import (
    encode_failure_report,
)
from kamerton_mojo.runner.report.report_parsing import (
    _parse_canonical_report,
    _ParsedReport,
)
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_protocol_error,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _admit_training_recipe_dtype,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)


def _test_complete_evidence(
    binding: PrivateMaxGpuQueryBinding,
) raises -> List[UInt8]:
    try:
        return encode_private_max_gpu_complete_evidence(binding)
    except error:
        raise Error("complete_evidence_fixture:" + error.message())


def _test_result_bytes(
    binding: PrivateMaxGpuQueryBinding,
    artifact: ArtifactReference,
    bytes: List[UInt8],
) raises -> List[UInt8]:
    try:
        return encode_private_max_capabilities_result(binding, artifact, bytes)
    except error:
        raise Error("capability_result_fixture:" + error.message())


def _test_identity(
    request: EngineRequest,
) raises -> AuthenticatedRunnerRequestIdentity:
    try:
        return _authenticate_request_identity(request)
    except error:
        raise Error("request_identity_fixture:" + error.identifier())


def _test_canonical(value: RunnerJsonValue) raises -> List[UInt8]:
    try:
        return canonical(value)
    except error:
        raise Error("canonical_fixture:" + error.message())


def _test_field(value: RunnerJsonValue, name: String) raises -> RunnerJsonValue:
    try:
        return field(value, name)
    except error:
        raise Error("field_fixture:" + error.message())


def _test_array(value: RunnerJsonValue) raises -> List[RunnerJsonValue]:
    try:
        return array(value)
    except error:
        raise Error("array_fixture:" + error.message())


def _test_text(value: RunnerJsonValue) raises -> String:
    try:
        return text(value)
    except error:
        raise Error("text_fixture:" + error.message())


def _test_json(bytes: List[UInt8]) raises -> RunnerJsonValue:
    try:
        return _json_value(bytes)
    except error:
        raise Error("json_fixture:" + error.message())


def _test_failure_report(
    request: EngineRequest, sha: String, failure: OperationFailure
) raises -> List[UInt8]:
    try:
        return encode_failure_report(request, sha, failure)
    except error:
        raise Error("failure_report_fixture:" + error.identifier())


def _test_parse_report(bytes: List[UInt8]) raises -> _ParsedReport:
    try:
        return _parse_canonical_report(bytes)
    except error:
        raise Error("parsed_report_fixture:" + error.identifier())


def _test_protocol_error(
    value: RunnerJsonValue, request: EngineRequest, code: Int32
) raises:
    try:
        _authenticate_protocol_error(value, request, code)
    except error:
        raise Error("protocol_error_fixture:" + error.identifier())


def _test_admit_recipe(request: EngineRequest) raises:
    try:
        _admit_training_recipe_dtype(request)
    except error:
        raise Error("recipe_fixture:" + error.message())
