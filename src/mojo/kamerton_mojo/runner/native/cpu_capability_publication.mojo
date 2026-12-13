"""CPU capabilities use the ordinary authenticated report-last publication transaction."""

from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerCapabilityAuthority,
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.errors import RunnerDispatchError
from kamerton_mojo.runner.native.cpu_capability_query import (
    CpuCapabilityQuery,
    capture_cpu_capability_query,
)
from kamerton_mojo.runner.native.cpu_capability_encoding import (
    encode_cpu_capability_evidence,
    encode_cpu_capabilities,
)
from kamerton_mojo.runner.graph.graph_engine import _cpu_route
from kamerton_mojo.runner.native.native_paths import build_repository_root
from kamerton_mojo.runner.native.native_publication import (
    NativeArtifactWriter,
    PreparedCapabilityPublication,
    _admit_capability_evidence_declaration,
    _capability_evidence_artifact,
    _run_native_capability_process,
)
from kamerton_mojo.runner.operation_failure import OperationFailure, _usage
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.request.request_semantics import (
    _same_execution,
    _same_reference,
)
from kamerton_mojo.runner.snapshot.snapshot_json import canonical
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RequestedExecution,
    RunnerJsonValue,
)


@fieldwise_init
struct CpuCapabilityAuthority(Movable, RunnerCapabilityAuthority):
    var query: CpuCapabilityQuery
    var evidence: ArtifactReference
    var retained_bytes: List[UInt8]

    def authenticate_capabilities(
        self,
        requested_execution: RequestedExecution,
        capability_evidence: ArtifactReference,
        capabilities: RunnerJsonValue,
    ) raises RunnerDispatchError:
        if not _same_execution(
            requested_execution, self.query.route
        ) or not _same_reference(capability_evidence, self.evidence):
            raise RunnerDispatchError.invalid_result
        var expected: List[UInt8]
        var actual: List[UInt8]
        try:
            expected = encode_cpu_capabilities(
                self.query, self.evidence, self.retained_bytes
            )
            actual = canonical(capabilities)
        except _:
            raise RunnerDispatchError.invalid_result
        if expected != actual:
            raise RunnerDispatchError.invalid_result

    def authenticate_refusal(
        self,
        requested_execution: RequestedExecution,
        reason_code: String,
        capability_predicate_id: String,
        predicate_value: Bool,
    ) raises RunnerDispatchError:
        # Missing emitted hardware proof never authorizes a false-predicate
        # refusal, and this publisher does not change ordinary CPU refusals.
        _ = requested_execution
        _ = reason_code
        _ = capability_predicate_id
        _ = predicate_value
        raise RunnerDispatchError.invalid_result


comptime PreparedCpuCapabilities = PreparedCapabilityPublication[
    CpuCapabilityAuthority
]


def prepare_cpu_capability_publication(
    request: EngineRequest, var query: CpuCapabilityQuery
) raises OperationFailure -> PreparedCpuCapabilities:
    _cpu_route(request)
    if not _same_execution(request.requested_execution(), query.route):
        raise _usage("cpu_capabilities_output_or_query_invalid")
    var declaration = _admit_capability_evidence_declaration(
        request, "cpu_capabilities_output_or_query_invalid"
    )
    var bytes = encode_cpu_capability_evidence(query)
    var artifact = _capability_evidence_artifact(declaration, bytes)
    var result = _json_value(encode_cpu_capabilities(query, artifact, bytes))
    var output = RunnerOutputPayload(declaration, bytes.copy())
    var authority = CpuCapabilityAuthority(query^, artifact, bytes^)
    return PreparedCpuCapabilities(authority^, output^, result^)


def _prepare_cpu_capabilities_process(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    arguments: List[String],
) raises OperationFailure -> PreparedCpuCapabilities:
    _ = inputs
    _cpu_route(request)
    var query = capture_cpu_capability_query(
        request.requested_execution(),
        arguments,
        build_repository_root("cpu_build_packaging_locator_unavailable"),
    )
    return prepare_cpu_capability_publication(request, query^)


def run_cpu_capabilities_process(
    request: EngineRequest,
    request_sha: String,
    directory: String,
    report_path: String,
    arguments: List[String],
    mut writer: NativeArtifactWriter,
) raises OperationFailure -> Int32:
    return _run_native_capability_process[
        CpuCapabilityAuthority, _prepare_cpu_capabilities_process
    ](request, request_sha, directory, report_path, arguments, writer)
