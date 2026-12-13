"""CPU and MAX GPU ordinary forward preparation and publication."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine import InitializedEngine, capture_parameters
from kamerton_mojo.engine.errors import EngineStateError
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.forward.forward_request import (
    ForwardAdmission,
    admit_forward,
)
from kamerton_mojo.runner.forward.forward_sequence_preparation import (
    prepare_forward_sequence,
)
from kamerton_mojo.runner.forward.forward_sequence_request import (
    ForwardSequenceBound,
    forward_sequence_count,
)
from kamerton_mojo.runner.graph.graph_engine import (
    EncodedForwardOutputs,
    ExecutionTarget,
    ForwardArtifactSelection,
    GraphEngine,
    resolve_execution_target,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.graph.graph_snapshot import (
    encode_graph_snapshot,
    graph_snapshot_provenance,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.parameter.parameter_producer_admission import (
    admit_parameter_producer,
    adopt_parameter_generation,
    require_graph_reset_authority,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_scalar_validation import (
    _positive_byte_count,
)
from kamerton_mojo.runner.request.request_semantics import (
    _authenticate_inputs,
    _validate_generic_request,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _payload,
    _payload_reference,
    _target,
    decode_tensor_view,
)
from kamerton_mojo.runner.types import (
    ArtifactReference,
    EngineRequest,
    RunnerJsonValue,
)
from kamerton_mojo.tensorpack import ResourceBudget


def _capture(
    model: ModelConfiguration, payload: RunnerInputPayload
) raises OperationFailure -> InitializedEngine:
    var reference = payload.reference()
    var count: UInt64
    try:
        count = _positive_byte_count(reference.byte_count())
    except _:
        raise _usage("invalid_parameter_byte_count")
    try:
        return capture_parameters(
            model, payload.bytes(), count, reference.sha256()
        )
    except error:
        if error == EngineStateError.non_finite:
            raise OperationFailure(3, False, error.identifier())
        if error == EngineStateError.parameter_inventory_mismatch:
            raise _usage(error.identifier())
        raise _io(error.identifier())


def _authenticate_forward_preparation_request(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    request_failure: String,
    input_failure: String,
) raises OperationFailure:
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage(request_failure)
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io(input_failure)
    if request.verb() != "forward":
        raise _usage("forward_verb_required")


def _forward_workload(
    configuration: ConfigurationRecord,
) raises OperationFailure -> WorkloadConfiguration:
    try:
        return configuration.workload_configuration()
    except _:
        raise _usage("forward_workload_absent")


def _forward_execution(
    configuration: ConfigurationRecord,
) raises OperationFailure -> ExecutionConfiguration:
    try:
        return configuration.execution_configuration()
    except _:
        raise _usage("invalid_forward_execution_configuration")


def _adopt_forward_parameter_authority(
    inputs: List[RunnerInputPayload],
    model: ModelConfiguration,
    mut engine: InitializedEngine,
) raises OperationFailure:
    var authority = admit_parameter_producer(inputs)
    require_graph_reset_authority(authority, inputs, model, engine)
    adopt_parameter_generation(
        engine, _payload(inputs, "parameters"), authority.generation
    )


def _admit_authenticated_forward(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    work_bound: ForwardSequenceBound = ForwardSequenceBound.one_shot,
) raises OperationFailure -> ForwardAdmission:
    _authenticate_forward_preparation_request(
        request,
        inputs,
        "invalid_forward_request",
        "invalid_forward_input_snapshot",
    )
    var admission = admit_forward(request)
    if admission.sequence_input_count != 0:
        admission.sequence_count = forward_sequence_count(
            inputs, admission.sequence_input_count, work_bound
        )
    return admission^


def _publish_forward_outputs(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    engine: InitializedEngine,
    encoded: EncodedForwardOutputs,
    producer: Optional[MojoSnapshotProducerIdentity],
    decisions: Optional[SnapshotConsumedVersions],
) raises OperationFailure -> PreparedGraphArtifacts:
    var outputs = List[RunnerOutputPayload]()
    var provenance = Optional[RunnerJsonValue]()
    for declaration in request.expected_outputs():
        if declaration.name() == "activation_cache":
            var reference = ArtifactReference(
                declaration.name(),
                declaration.contract_id(),
                declaration.media_type(),
                declaration.path(),
                String(len(encoded.cache_bytes)),
                encoded.cache_sha,
            )
            var snapshot = encode_graph_snapshot(
                request,
                engine,
                True,
                _payload_reference(inputs, "input"),
                Optional[ArtifactReference](),
                reference,
                encoded.cache_bytes,
                ResourceBudget(
                    UInt64(len(encoded.cache_bytes)),
                    UInt32.MAX,
                    UInt64(len(encoded.cache_bytes)),
                ),
                producer.value(),
                decisions.value(),
            )
            provenance = Optional[RunnerJsonValue](
                graph_snapshot_provenance(snapshot)
            )
            outputs.append(
                RunnerOutputPayload(declaration, encoded.cache_bytes.copy())
            )
            continue
        outputs.append(
            RunnerOutputPayload(
                declaration,
                encoded.output_bytes.copy() if declaration.name()
                == "output" else encoded.loss_bytes.copy(),
            )
        )
    return PreparedGraphArtifacts(outputs^, provenance^)


def prepare_forward_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: Optional[MojoSnapshotProducerIdentity] = Optional[
        MojoSnapshotProducerIdentity
    ](),
    decisions: Optional[SnapshotConsumedVersions] = Optional[
        SnapshotConsumedVersions
    ](),
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Execute CPU or MAX GPU forward and optional loss/cache once."""
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    var admission = _admit_authenticated_forward(request, inputs)
    if admission.has_cache and (not producer or not decisions):
        raise _unimplemented(
            "forward_cache_requires_actual_producer_and_decision_bindings"
        )
    var workload = _forward_workload(admission.configuration)
    var execution = _forward_execution(admission.configuration)
    var model = admission.configuration.model_configuration()
    var engine = _capture(model, _payload(inputs, "parameters"))
    if admission.has_parameter_report:
        _adopt_forward_parameter_authority(inputs, model, engine)
    if admission.sequence_input_count != 0:
        return prepare_forward_sequence(
            resolved, request, inputs, engine^, admission^
        )
    var input = decode_tensor_view(
        _payload(inputs, "input"),
        "input",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        "fp32",
    )
    var target_view = Optional[TensorView]()
    if admission.has_loss:
        target_view = Optional[TensorView](
            _target(admission.configuration, _payload(inputs, "target"))
        )
    var graph_engine = GraphEngine(resolved)
    var encoded = graph_engine.execute_forward(
        request,
        admission.configuration,
        workload,
        execution,
        engine,
        input,
        target_view,
        ForwardArtifactSelection(admission.has_loss, admission.has_cache),
    )
    return _publish_forward_outputs(
        request, inputs, engine, encoded, producer, decisions
    )


def prepare_forward(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises OperationFailure -> List[RunnerOutputPayload]:
    """Cache-free source adapter; cached success requires producer context."""
    return prepare_forward_artifacts(request, inputs).outputs()
