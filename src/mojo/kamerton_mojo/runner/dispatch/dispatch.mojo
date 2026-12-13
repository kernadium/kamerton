"""One authenticated ordinary runner dispatch and output transaction."""

from std.collections import List

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.artifact.artifact_publication import (
    _admit_authenticated_artifact,
    _admit_authenticated_publication,
    publish_artifacts,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactPublicationWriter,
    AuthenticatedArtifactBytes,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerCapabilityAuthority,
    RunnerDispatchExecutor,
    RunnerDispatchRequest,
    RunnerExecutionResult,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.ordered_batch import (
    _admit_single_request_result,
    RunnerSingleRequestResult,
)
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_runner_result,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
    _same_output,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _is_nonempty_path,
)
from kamerton_mojo.runner.types import EngineRequest


def _validate_result_output_set(
    request: EngineRequest, result: RunnerExecutionResult
) raises RunnerDispatchError:
    if result.exit_code() != 0:
        if result.output_count() != 0:
            raise RunnerDispatchError.output_set_mismatch
        return
    var expected = request.expected_outputs()
    if result.output_count() != UInt64(len(expected)):
        raise RunnerDispatchError.output_set_mismatch
    for index in range(result.output_count()):
        if not _same_output(
            result.output_at(index).declaration(), expected[Int(index)]
        ):
            raise RunnerDispatchError.output_set_mismatch


def _validate_report_destination(
    request: EngineRequest, report_destination: String
) raises RunnerDispatchError:
    if not _is_nonempty_path(report_destination):
        raise RunnerDispatchError.invalid_request
    var expected = request.expected_outputs()
    for declaration in expected:
        if declaration.path() == report_destination:
            raise RunnerDispatchError.output_set_mismatch


def _result_artifacts(
    result: RunnerExecutionResult,
) raises RunnerDispatchError -> List[AuthenticatedArtifactBytes]:
    var artifacts = List[AuthenticatedArtifactBytes](
        capacity=Int(result.output_count())
    )
    for index in range(result.output_count()):
        var output = result.output_at(index)
        var declaration = output.declaration()
        var bytes = output.bytes()
        var digest: String
        try:
            digest = _sha256_hex(bytes)
        except _:
            raise RunnerDispatchError.invalid_result
        try:
            artifacts.append(
                _admit_authenticated_artifact(
                    declaration.path(), bytes^, digest, False
                )
            )
        except _:
            raise RunnerDispatchError.invalid_result
    return artifacts^


def _report_artifact(
    destination: String, result: RunnerExecutionResult
) raises RunnerDispatchError -> AuthenticatedArtifactBytes:
    var bytes = result.report_bytes()
    var digest: String
    try:
        digest = _sha256_hex(bytes)
    except _:
        raise RunnerDispatchError.invalid_result
    try:
        return _admit_authenticated_artifact(destination, bytes^, digest, True)
    except _:
        raise RunnerDispatchError.invalid_result


def _single_result(
    exit_code: Int32, published: Bool, bytes: List[UInt8]
) raises RunnerDispatchError -> RunnerSingleRequestResult:
    try:
        return _admit_single_request_result(exit_code, published, bytes)
    except _:
        raise RunnerDispatchError.executor_contract_violation


def _io_failure_result() raises RunnerDispatchError -> (
    RunnerSingleRequestResult
):
    var empty = List[UInt8]()
    return _single_result(4, False, empty)


def dispatch[
    Executor: RunnerDispatchExecutor,
    CapabilityAuthority: RunnerCapabilityAuthority,
    ArtifactWriter: ArtifactPublicationWriter,
](
    request: RunnerDispatchRequest,
    mut executor: Executor,
    authority: CapabilityAuthority,
    mut writer: ArtifactWriter,
) raises RunnerDispatchError -> RunnerSingleRequestResult:
    """Execute one admitted route and publish its authenticated report once."""
    var engine_request = request.request()
    var inputs = request.inputs()
    var identity = _authenticate_request_identity(engine_request)
    var route = _admit_dispatch_semantics(engine_request, inputs)
    _validate_report_destination(engine_request, request.report_destination())
    var report_exists: Bool
    try:
        report_exists = writer.artifact_exists(request.report_destination())
    except _:
        return _io_failure_result()
    if report_exists:
        return _io_failure_result()
    var result: RunnerExecutionResult
    try:
        result = executor.execute(
            route,
            engine_request.copy(),
            identity.sha256(),
            request.inputs(),
        )
    except _:
        raise RunnerDispatchError.executor_contract_violation
    _validate_result_output_set(engine_request, result)
    _authenticate_runner_result(engine_request, identity, result, authority)
    var outputs = _result_artifacts(result)
    var report = _report_artifact(request.report_destination(), result)
    try:
        var publication = _admit_authenticated_publication(
            engine_request.output_directory(), outputs^, report^
        )
        _ = publish_artifacts(publication, writer)
    except _:
        return _io_failure_result()
    return _single_result(result.exit_code(), True, result.report_bytes())
