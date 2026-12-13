"""Native POSIX implementation of the existing all-or-none report-last publication port."""

from std.collections import List
from std.ffi import external_call
from std.memory import Pointer

from kamerton_mojo.cryptography.sha256 import _sha256_hex
from kamerton_mojo.runner.artifact.artifact_publication import (
    _admit_authenticated_publication,
    publish_artifacts,
)
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactPublicationWriter,
    ArtifactWrite,
    ArtifactWriteReceipt,
    AuthenticatedArtifactBytes,
)
from kamerton_mojo.runner.dispatch.dispatch import (
    _report_artifact,
    _result_artifacts,
    _validate_result_output_set,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerCapabilityAuthority,
    RunnerExecutionResult,
    RunnerInputPayload,
    RunnerOutputPayload,
    _RUNNER_EXECUTION_ADMISSION,
)
from kamerton_mojo.runner.errors import (
    ArtifactPublicationError,
    RunnerDispatchError,
)
from kamerton_mojo.runner.forward.forward_sequence_request import (
    ForwardSequenceBound,
)
from kamerton_mojo.runner.native.native_files import read_fd, read_file
from kamerton_mojo.runner.native.native_forward_sequence_inputs import (
    capture_forward_sequence_control,
)
from kamerton_mojo.runner.native.native_paths import (
    absolute_path,
    require_contained,
)
from kamerton_mojo.runner.native.native_snapshot_context import _digest
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _admit_training_recipe_dtype,
    _io,
    _usage,
)
from kamerton_mojo.runner.report.report_production import (
    encode_failure_report,
    encode_success_report,
)
from kamerton_mojo.runner.report.report_validation import (
    _authenticate_runner_result,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RequestedExecution,
    RunnerJsonValue,
)


# Process-local opaque C allocation; never dereferenced or serialized by Mojo.
comptime ArtifactStageHandle = Pointer[UInt8, MutAnyOrigin]


def _stage_bytes(
    handle: ArtifactStageHandle, bytes: List[UInt8]
) raises ArtifactPublicationError -> String:
    var fd = external_call["kamerton_mojo_fs_stage_fd", Int32](handle)
    var offset = 0
    while offset < len(bytes):
        var written = external_call["kamerton_mojo_fs_write", Int64](
            fd,
            bytes.unsafe_ptr().unsafe_offset(offset),
            UInt64(len(bytes) - offset),
        )
        if written <= 0 or written > Int64(len(bytes) - offset):
            raise ArtifactPublicationError.output_commit_failed
        offset += Int(written)
    if (
        external_call["kamerton_mojo_fs_sync", Int32](fd) != 0
        or external_call["kamerton_mojo_fs_rewind", Int32](fd) != 0
    ):
        raise ArtifactPublicationError.output_commit_failed
    var retained: List[UInt8]
    try:
        retained = read_fd(fd, UInt64(len(bytes)))
    except _:
        raise ArtifactPublicationError.output_commit_failed
    var expected: String
    var actual: String
    try:
        expected = _sha256_hex(bytes)
        actual = _sha256_hex(retained)
    except _:
        raise ArtifactPublicationError.output_commit_failed
    if len(retained) != len(bytes) or actual != expected:
        raise ArtifactPublicationError.output_commit_failed
    return actual


def _rollback_stages(
    handles: List[ArtifactStageHandle],
) raises ArtifactPublicationError:
    var failed = False
    for index in range(len(handles) - 1, -1, -1):
        failed = (
            external_call["kamerton_mojo_fs_release", Int32](
                handles[index], Int32(1)
            )
            != 0
            or failed
        )
    if failed:
        raise ArtifactPublicationError.output_cleanup_failed


struct NativeArtifactWriter(ArtifactPublicationWriter, Movable):
    var _request_directory: String
    var _output_directory: String

    def __init__(
        out self, request_directory: String, output_directory: String
    ) raises OperationFailure:
        self._request_directory = request_directory
        self._output_directory = absolute_path(
            request_directory, output_directory
        )
        var root = self._output_directory
        if (
            external_call["kamerton_mojo_fs_directory", Int32](
                root.as_c_string_span().ptr()
            )
            != 0
        ):
            raise _io("output_directory_must_exist_without_symlink_ancestry")

    def _resolve(
        self, declaration: String
    ) raises ArtifactPublicationError -> String:
        try:
            var resolved = absolute_path(self._request_directory, declaration)
            require_contained(self._output_directory, resolved)
            return resolved
        except _:
            raise ArtifactPublicationError.path_escape

    def artifact_exists(
        self, destination: String
    ) raises ArtifactPublicationError -> Bool:
        var resolved = self._resolve(destination)
        var exists = external_call["kamerton_mojo_fs_exists", Int32](
            resolved.as_c_string_span().ptr()
        )
        if exists < 0:
            raise ArtifactPublicationError.path_escape
        return exists != 0

    def _admit_destinations(
        self, writes: List[ArtifactWrite]
    ) raises ArtifactPublicationError -> List[String]:
        var destinations = List[String]()
        for index in range(len(writes)):
            if writes[index].is_report() != (index == len(writes) - 1):
                raise ArtifactPublicationError.output_set_mismatch
            var resolved = self._resolve(writes[index].destination())
            for previous in destinations:
                if previous == resolved:
                    raise ArtifactPublicationError.output_set_mismatch
            if self.artifact_exists(writes[index].destination()):
                raise ArtifactPublicationError.output_already_exists
            destinations.append(resolved)
        return destinations^

    def publish_create_once(
        mut self, output_directory: String, var writes: List[ArtifactWrite]
    ) raises ArtifactPublicationError -> List[ArtifactWriteReceipt]:
        var root: String
        try:
            root = absolute_path(self._request_directory, output_directory)
        except _:
            raise ArtifactPublicationError.path_escape
        if root != self._output_directory or len(writes) == 0:
            raise ArtifactPublicationError.output_set_mismatch
        var destinations = self._admit_destinations(writes)
        var handles = List[ArtifactStageHandle]()
        var receipts = List[ArtifactWriteReceipt]()
        try:
            for index in range(len(writes)):
                var destination = destinations[index]
                var handle = external_call[
                    "kamerton_mojo_fs_stage", Optional[ArtifactStageHandle]
                ](destination.as_c_string_span().ptr())
                if not handle:
                    raise ArtifactPublicationError.output_commit_failed
                handles.append(handle.value())
                var digest = _stage_bytes(handle.value(), writes[index].bytes())
                receipts.append(
                    ArtifactWriteReceipt(
                        writes[index].destination(),
                        writes[index].byte_count(),
                        digest,
                    )
                )
            # Every temporary sibling was fsynced and independently reread before the first final link.
            for handle in handles:
                if (
                    external_call["kamerton_mojo_fs_publish", Int32](handle)
                    != 0
                ):
                    raise ArtifactPublicationError.output_commit_failed
        except error:
            _rollback_stages(handles)
            raise error
        for handle in handles:
            _ = external_call["kamerton_mojo_fs_release", Int32](
                handle, Int32(0)
            )
        return receipts^


struct _UnregisteredCandidateCapabilities(
    ImplicitlyCopyable, RunnerCapabilityAuthority
):
    """Without a captured query, catalog membership grants no predicate authority."""

    def __init__(out self):
        pass

    def authenticate_capabilities(
        self,
        requested_execution: RequestedExecution,
        capability_evidence: ArtifactReference,
        capabilities: RunnerJsonValue,
    ) raises RunnerDispatchError:
        _ = requested_execution
        _ = capability_evidence
        _ = capabilities
        raise RunnerDispatchError.invalid_result

    def authenticate_refusal(
        self,
        requested_execution: RequestedExecution,
        reason_code: String,
        capability_predicate_id: String,
        predicate_value: Bool,
    ) raises RunnerDispatchError:
        _ = requested_execution
        _ = reason_code
        _ = capability_predicate_id
        _ = predicate_value
        raise RunnerDispatchError.invalid_result


def _capture_inputs(
    request: EngineRequest,
    directory: String,
    forward_bound: ForwardSequenceBound = ForwardSequenceBound.one_shot,
    var precaptured_train_control: Optional[RunnerInputPayload] = None,
) raises OperationFailure -> List[RunnerInputPayload]:
    var forward_control = capture_forward_sequence_control(
        request, directory, forward_bound
    )
    var payloads = List[RunnerInputPayload]()
    for reference in request.inputs():
        if forward_control and reference.name() == "forward_sequence_control":
            payloads.append(forward_control.value().copy())
            continue
        if (
            precaptured_train_control
            and reference.name() == "train_sequence_control"
        ):
            payloads.append(precaptured_train_control.value().copy())
            continue
        var count: UInt64
        try:
            count = _positive_byte_count(reference.byte_count())
        except _:
            raise _usage("invalid_native_input_byte_count")
        var path = absolute_path(directory, reference.path())
        payloads.append(RunnerInputPayload(reference, read_file(path, count)))
    return payloads^


def _normalize_native_failure(
    verb: String, error: OperationFailure
) -> OperationFailure:
    """Mark unspecified cached-backward failures as not having begun execution."""
    if verb == "backward-from-cache" and error.cache_disposition() == 0:
        return error.with_cache_disposition(False)
    return error


def _admit_capability_evidence_declaration(
    request: EngineRequest, refusal: String
) raises OperationFailure -> OutputDeclaration:
    var declarations = request.expected_outputs()
    if request.verb() != "capabilities" or len(declarations) != 1:
        raise _usage(refusal)
    var declaration = declarations[0]
    if (
        declaration.name() != "capability_evidence"
        or declaration.contract_id() != "kamerton:engine_protocol:1.0"
        or declaration.media_type() != "application/json"
    ):
        raise _usage(refusal)
    return declaration


def _capability_evidence_artifact(
    declaration: OutputDeclaration, bytes: List[UInt8]
) raises OperationFailure -> ArtifactReference:
    return ArtifactReference(
        declaration.name(),
        declaration.contract_id(),
        declaration.media_type(),
        declaration.path(),
        String(len(bytes)),
        _digest(bytes),
    )


def _publish_native_operation[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    request: EngineRequest,
    request_sha: String,
    report_path: String,
    mut writer: NativeArtifactWriter,
    var outputs: List[RunnerOutputPayload],
    provenance: Optional[RunnerJsonValue],
    failure: Optional[OperationFailure],
    capabilities: Optional[RunnerJsonValue],
    authority: CapabilityAuthority,
) raises OperationFailure -> Int32:
    """Report-last publication transaction shared across CPU and MAX GPU."""
    var report_bytes: List[UInt8]
    var code = Int32(0)
    var artifacts: List[AuthenticatedArtifactBytes]
    var report: AuthenticatedArtifactBytes
    try:
        if failure:
            code = failure.value().exit_code()
            report_bytes = encode_failure_report(
                request, request_sha, failure.value()
            )
        else:
            report_bytes = encode_success_report(
                request, request_sha, outputs, provenance, capabilities
            )
        var result = RunnerExecutionResult(
            code,
            request.requested_execution(),
            outputs^,
            report_bytes^,
            _RUNNER_EXECUTION_ADMISSION,
        )
        var identity = _authenticate_request_identity(request)
        _validate_result_output_set(request, result)
        _authenticate_runner_result(request, identity, result, authority)
        artifacts = _result_artifacts(result)
        report = _report_artifact(report_path, result)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    try:
        var publication = _admit_authenticated_publication(
            request.output_directory(), artifacts^, report^
        )
        _ = publish_artifacts(publication, writer)
    except _:
        raise _io("native_result_or_publication_failed")
    return code


@fieldwise_init
struct PreparedCapabilityPublication[
    CapabilityAuthority: RunnerCapabilityAuthority & Movable & Deinitable
](Movable):
    var authority: Self.CapabilityAuthority
    var evidence_output: RunnerOutputPayload
    var capabilities: RunnerJsonValue

    def outputs(self) -> List[RunnerOutputPayload]:
        var outputs = List[RunnerOutputPayload]()
        outputs.append(self.evidence_output.copy())
        return outputs^


def _run_native_capability_process[
    CapabilityAuthority: RunnerCapabilityAuthority & Movable & Deinitable,
    prepare: def(
        EngineRequest, List[RunnerInputPayload], List[String]
    ) thin raises OperationFailure -> PreparedCapabilityPublication[
        CapabilityAuthority
    ],
    admit_training_recipe_dtype: Bool = False,
](
    request: EngineRequest,
    request_sha: String,
    directory: String,
    report_path: String,
    arguments: List[String],
    mut writer: NativeArtifactWriter,
) raises OperationFailure -> Int32:
    var prepared: PreparedCapabilityPublication[CapabilityAuthority]
    try:
        var inputs = _capture_inputs(request, directory)
        comptime if admit_training_recipe_dtype:
            _admit_training_recipe_dtype(request)
        try:
            _ = _admit_dispatch_semantics(request, inputs)
        except error:
            raise OperationFailure(error.exit_code(), False, error.identifier())
        prepared = prepare(request, inputs, arguments)
    except error:
        return _publish_native_capability_failure(
            request, request_sha, report_path, writer, error
        )
    return _publish_native_capability_success(
        request,
        request_sha,
        report_path,
        writer,
        prepared.outputs(),
        prepared.capabilities,
        prepared.authority,
    )


def _publish_native_capability_failure(
    request: EngineRequest,
    request_sha: String,
    report_path: String,
    mut writer: NativeArtifactWriter,
    error: OperationFailure,
) raises OperationFailure -> Int32:
    return _publish_native_operation(
        request,
        request_sha,
        report_path,
        writer,
        List[RunnerOutputPayload](),
        Optional[RunnerJsonValue](),
        Optional(error),
        Optional[RunnerJsonValue](),
        _UnregisteredCandidateCapabilities(),
    )


def _publish_native_capability_success[
    CapabilityAuthority: RunnerCapabilityAuthority
](
    request: EngineRequest,
    request_sha: String,
    report_path: String,
    mut writer: NativeArtifactWriter,
    var outputs: List[RunnerOutputPayload],
    capabilities: RunnerJsonValue,
    authority: CapabilityAuthority,
) raises OperationFailure -> Int32:
    return _publish_native_operation(
        request,
        request_sha,
        report_path,
        writer,
        outputs^,
        Optional[RunnerJsonValue](),
        Optional[OperationFailure](),
        Optional(capabilities.copy()),
        authority,
    )
