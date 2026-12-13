"""Exact current activation cache admission."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.errors import EngineStateError
from kamerton_mojo.engine.portable.portable_cache_validation import (
    validate_activation_cache_parameters,
    validate_activation_cache_payload,
)
from kamerton_mojo.engine.state import EngineStateArtifact, load_state
from kamerton_mojo.runner.activation_cache.activation_cache_identity import (
    _count,
    _reference,
    _same_content,
)
from kamerton_mojo.runner.activation_cache.activation_cache_producer_admission import (
    admit_forward_cache_producer,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.forward.forward_preparation import _capture
from kamerton_mojo.runner.graph.graph_snapshot import encode_graph_snapshot
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_json import digest, equal, field
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import _payload
from kamerton_mojo.runner.types import ArtifactReference, EngineRequest
from kamerton_mojo.tensorpack import ResourceBudget, TensorRecord


@fieldwise_init
struct AuthenticatedActivationCache(Movable):
    var engine: InitializedEngine
    var records: List[TensorRecord]
    var original_input: ArtifactReference


def admit_activation_cache(
    request: EngineRequest,
    configuration: ConfigurationRecord,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> AuthenticatedActivationCache:
    var evidence = admit_forward_cache_producer(
        request, configuration, inputs, producer, decisions
    )
    var snapshot = evidence.snapshot.copy()
    var parameters = _payload(inputs, "parameters")
    var parameter_reference = parameters.reference()
    if not _same_content(
        parameter_reference, _reference(evidence.request.inputs(), "parameters")
    ):
        raise _usage("cache_producer_parameters_differ")
    var cache = _payload(inputs, "activation_cache")
    var cache_reference = cache.reference()
    var engine = _capture(configuration.model_configuration(), parameters)
    var fingerprint = digest(field(snapshot, "parameter_fingerprint_sha256"))
    if fingerprint != engine.parameter_fingerprint_sha256():
        raise _usage("cache_parameter_fingerprint_mismatch")
    var generation = digest(field(snapshot, "parameter_generation_id"))
    var parameter_count = _count(parameter_reference)
    try:
        var parameter_artifact = EngineStateArtifact(
            parameter_count,
            parameter_reference.sha256(),
            generation,
            fingerprint,
        )
        load_state(engine, parameters.bytes(), parameter_artifact)
    except _:
        raise _io("cache_parameter_generation_adoption_failed")
    var cache_bytes = cache.bytes()
    var count = _count(cache_reference)
    var expected = encode_graph_snapshot(
        evidence.request,
        engine,
        True,
        evidence.original_input,
        Optional[ArtifactReference](),
        evidence.produced_cache,
        cache_bytes,
        ResourceBudget(count, UInt32.MAX, count),
        producer,
        decisions,
    )
    equal(snapshot, expected, "activation_cache_v1")
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    try:
        workload = configuration.workload_configuration()
        execution = configuration.execution_configuration()
    except _:
        raise _usage("cache_requires_complete_workload_execution")
    var records: List[TensorRecord]
    try:
        var artifact = EngineStateArtifact(
            count, cache_reference.sha256(), generation, fingerprint
        )
        records = validate_activation_cache_payload(
            engine.model_configuration(),
            workload,
            execution,
            cache_bytes,
            artifact,
        )
        validate_activation_cache_parameters(engine, execution, records)
    except error:
        if error == EngineStateError.non_finite:
            raise OperationFailure(3, False, error.identifier())
        raise _io(error.identifier())
    return AuthenticatedActivationCache(
        engine^, records^, evidence.original_input
    )
