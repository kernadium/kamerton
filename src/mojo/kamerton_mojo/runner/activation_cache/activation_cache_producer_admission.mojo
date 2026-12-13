"""Exact current activation cache producer admission."""

from std.collections import (
    List,
)
from kamerton_mojo.configuration import (
    ConfigurationRecord,
    WorkloadConfiguration,
    ExecutionConfiguration,
)
from kamerton_mojo.engine import (
    validate_activation_cache_payload,
)
from kamerton_mojo.cryptography.sha256 import (
    _sha256_hex,
)
from kamerton_mojo.runner.canonical_json import (
    _append_ascii,
)
from kamerton_mojo.engine.errors import (
    EngineStateError,
)
from kamerton_mojo.engine.state import (
    EngineStateArtifact,
)
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
)
from kamerton_mojo.runner.forward.forward_request import (
    admit_forward,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    require_snapshot_versions,
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.report.report_parsing import (
    _is_null,
    _parse_canonical_report,
    _ParsedReport,
)
from kamerton_mojo.runner.request.request_semantics import (
    _same_execution,
    _validate_generic_request,
)
from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.runner.snapshot.snapshot_json import (
    array,
    canonical,
    closed,
    digest,
    equal,
    field,
    single,
)
from kamerton_mojo.runner.snapshot.snapshot_inventory import (
    _append_content_identity,
    parameter_inventory,
    payload_inventory,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _payload,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    OutputDeclaration,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import (
    ResourceBudget,
)
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _reference,
    _same_content,
    _count,
)
from kamerton_mojo.runner.graph.graph_snapshot_admission import (
    _snapshot_shape,
)


@fieldwise_init
struct AuthenticatedForwardCacheProducer(Movable):
    var request: EngineRequest
    var snapshot: RunnerJsonValue
    var original_input: ArtifactReference
    var produced_cache: ArtifactReference


def _admit_cache_producer_report(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises OperationFailure -> _ParsedReport:
    var report_payload = _payload(inputs, "activation_cache_report")
    var report: _ParsedReport
    try:
        report = _parse_canonical_report(report_payload.bytes())
    except _:
        raise _io("invalid_current_activation_cache_producer_report")
    if not _is_lowercase_sha256(report.request_sha256):
        raise _io("invalid_cache_producer_request_digest")
    for output in report.outputs:
        _ = _count(output)
        if not _is_lowercase_sha256(output.sha256()):
            raise _io("invalid_cache_producer_output_digest")
    if (
        report.contract_id != "kamerton:engine_protocol:1.0"
        or report.exit_code != 0
        or report.status != "success"
        or not _is_null(report.refusal)
        or not _is_null(report.protocol_error)
        or not _is_null(report.capabilities)
    ):
        raise _usage("activation_cache_requires_successful_numerical_producer")
    if report.verb != "forward":
        raise _usage("activation_cache_requires_forward_producer")
    if not _same_execution(
        report.requested_execution, report.resolved_execution
    ) or not _same_execution(
        report.requested_execution, request.requested_execution()
    ):
        raise _usage("activation_cache_producer_route_mismatch")
    return report^


def _cache_producer_request(
    request: EngineRequest, report: _ParsedReport
) raises OperationFailure -> EngineRequest:
    var outputs = List[OutputDeclaration]()
    for output in report.outputs:
        outputs.append(
            OutputDeclaration(
                output.name(),
                output.contract_id(),
                output.media_type(),
                output.path(),
            )
        )
    # Role/configuration admission projection only: this is not reconstructed historical request-byte authority.
    var producer_request = EngineRequest(
        report.contract_id,
        report.request_id,
        "forward",
        request.output_directory(),
        report.requested_execution,
        False,
        request.configuration(),
        report.inputs.copy(),
        outputs^,
        List[UInt8](),
    )
    try:
        _validate_generic_request(producer_request)
    except _:
        raise _io("invalid_current_cache_producer_artifact_shape")
    var admitted = admit_forward(producer_request)
    if not admitted.has_cache:
        raise _usage("forward_producer_did_not_publish_cache")
    return producer_request^


def _cache_producer_snapshot(
    report: _ParsedReport, producer: MojoSnapshotProducerIdentity
) raises OperationFailure -> RunnerJsonValue:
    var provenance = report.provenance.copy()
    closed(
        provenance,
        [
            "selftest",
            "snapshots",
            "source_state_configuration_sha256",
            "train_steps",
            "update_evidence",
        ],
    )
    for name in [
        "selftest",
        "source_state_configuration_sha256",
        "update_evidence",
    ]:
        if not _is_null(field(provenance, name)):
            raise _usage("activation_cache_requires_graph_only_provenance")
    var train_steps = array(field(provenance, "train_steps"))
    if len(train_steps) != 0:
        raise _usage("activation_cache_requires_empty_train_steps")
    var snapshot = single(field(provenance, "snapshots"))
    _snapshot_shape(snapshot)
    var actual_producer = field(snapshot, "producer_identity")
    equal(actual_producer, _json_value(producer.bytes()), "producer_identity")
    return snapshot^


def _require_cache_governing_snapshot(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    snapshot: RunnerJsonValue,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure:
    require_snapshot_versions(snapshot, decisions)
    var configuration_sha: String
    var configuration_bytes = canonical(request.configuration())
    try:
        configuration_sha = _sha256_hex(configuration_bytes)
    except _:
        raise _io("cache_configuration_digest_failed")
    if digest(field(snapshot, "configuration_sha256")) != configuration_sha:
        raise _usage("cache_complete_configuration_mismatch")
    if (
        digest(field(snapshot, "parameter_inventory_sha256"))
        != parameter_inventory(configuration.model_configuration()).sha256()
    ):
        raise _usage("cache_parameter_inventory_mismatch")
    for name in [
        "target_artifact_identity",
        "optimizer_state_identity",
        "prng_identity",
    ]:
        if not _is_null(field(snapshot, name)):
            raise _usage("cache_graph_snapshot_requires_null:" + name)


def _require_cache_original_execution(
    request: EngineRequest,
    snapshot: RunnerJsonValue,
    original_input: ArtifactReference,
) raises OperationFailure:
    var original_bytes = List[UInt8]()
    _append_content_identity(original_bytes, original_input)
    equal(
        single(field(snapshot, "input_artifact_identities")),
        _json_value(original_bytes),
        "original_input",
    )
    var execution_json = field(
        request.configuration(), "execution_configuration"
    )
    var executions = field(snapshot, "execution_identities")
    equal(
        field(executions, "requested_execution"),
        execution_json,
        "requested_execution",
    )
    equal(
        field(executions, "resolved_execution"),
        execution_json,
        "resolved_execution",
    )
    var tuple_bytes = List[UInt8]()
    _append_ascii(
        tuple_bytes,
        '{"payload_artifact_name":"activation_cache","phase":"forward","producer_verb":"forward","type":"activation_cache_v1"}',
    )
    equal(
        field(snapshot, "snapshot_identity"),
        _json_value(tuple_bytes),
        "forward_producer_tuple",
    )


def _require_cache_payload_inventory(
    cache_bytes: List[UInt8],
    cache_reference: ArtifactReference,
    count: UInt64,
    snapshot: RunnerJsonValue,
) raises OperationFailure:
    var physical = payload_inventory(
        cache_bytes, cache_reference, ResourceBudget(count, UInt32.MAX, count)
    )
    var inventory = field(snapshot, "payload_inventory_identity")
    equal(
        field(inventory, "records"),
        _json_value(physical.bytes()),
        "cache_physical_records",
    )
    if digest(field(inventory, "records_sha256")) != physical.sha256():
        raise _io("cache_record_inventory_digest_mismatch")
    var artifact_bytes = List[UInt8]()
    _append_content_identity(artifact_bytes, cache_reference)
    equal(
        field(inventory, "artifact"),
        _json_value(artifact_bytes),
        "cache_content_identity",
    )


def _require_cache_payload_restorable(
    configuration: ConfigurationRecord,
    snapshot: RunnerJsonValue,
    cache_bytes: List[UInt8],
    cache_reference: ArtifactReference,
    count: UInt64,
) raises OperationFailure:
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    try:
        workload = configuration.workload_configuration()
        execution = configuration.execution_configuration()
    except _:
        raise _usage("cache_requires_complete_workload_execution")
    var generation = digest(field(snapshot, "parameter_generation_id"))
    var fingerprint = digest(field(snapshot, "parameter_fingerprint_sha256"))
    try:
        var artifact = EngineStateArtifact(
            count, cache_reference.sha256(), generation, fingerprint
        )
        _ = validate_activation_cache_payload(
            configuration.model_configuration(),
            workload,
            execution,
            cache_bytes,
            artifact,
        )
    except error:
        if error == EngineStateError.non_finite:
            raise OperationFailure(3, False, error.identifier())
        raise _io(error.identifier())


def admit_forward_cache_producer(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> AuthenticatedForwardCacheProducer:
    """Caller authenticates all declared immutable bytes first; no ambient reads or graph replay occur."""
    var report = _admit_cache_producer_report(request, inputs)
    var producer_request = _cache_producer_request(request, report)
    var snapshot = _cache_producer_snapshot(report, producer)
    var original_input = _reference(report.inputs, "input")
    var cache = _payload(inputs, "activation_cache")
    var cache_reference = cache.reference()
    var produced_cache = _reference(report.outputs, "activation_cache")
    if not _same_content(cache_reference, produced_cache):
        raise _usage("cache_producer_output_differs")
    _require_cache_governing_snapshot(
        request, configuration, snapshot, decisions
    )
    _require_cache_original_execution(request, snapshot, original_input)
    var cache_bytes = cache.bytes()
    var count = _count(cache_reference)
    _require_cache_payload_inventory(
        cache_bytes, cache_reference, count, snapshot
    )
    _require_cache_payload_restorable(
        configuration, snapshot, cache_bytes, cache_reference, count
    )
    return AuthenticatedForwardCacheProducer(
        producer_request^, snapshot^, original_input, produced_cache
    )
