"""CPU and MAX GPU ordinary backward preparation and publication."""

from std.collections import List

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.runner.backward.backward_request import admit_backward
from kamerton_mojo.runner.dispatch.dispatch_types import (
    RunnerInputPayload,
    RunnerOutputPayload,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    _adopt_forward_parameter_authority,
    _capture,
)
from kamerton_mojo.runner.graph.graph_engine import (
    EncodedBackwardOutputs,
    ExecutionTarget,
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
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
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
from kamerton_mojo.tensorpack import ResourceBudget, hash_tensor_pack


def admit_backward_request_and_inputs(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    request_refusal: String,
    input_refusal: String,
) raises OperationFailure:
    """Authenticate one reverse request and its declared input snapshots."""
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage(request_refusal)
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io(input_refusal)


def publish_backward_outputs(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    engine: InitializedEngine,
    original_input: ArtifactReference,
    encoded: EncodedBackwardOutputs,
    producer: Optional[MojoSnapshotProducerIdentity],
    decisions: Optional[SnapshotConsumedVersions],
    digest_refusal: String,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Publish both reverse TensorPacks; gradient snapshots carry provenance."""
    if Bool(producer) != Bool(decisions):
        raise _usage("backward_producer_and_decision_bindings_must_be_paired")
    var outputs = List[RunnerOutputPayload]()
    var provenance = Optional[RunnerJsonValue]()
    var gradient_sha = String("")
    if producer:
        try:
            gradient_sha = hash_tensor_pack(encoded.gradient_bytes)
        except _:
            raise _io(digest_refusal)
    for declaration in request.expected_outputs():
        if producer and declaration.name() == "gradient_snapshot":
            var reference = ArtifactReference(
                declaration.name(),
                declaration.contract_id(),
                declaration.media_type(),
                declaration.path(),
                String(len(encoded.gradient_bytes)),
                gradient_sha,
            )
            var snapshot = encode_graph_snapshot(
                request,
                engine,
                False,
                original_input,
                Optional[ArtifactReference](
                    _payload_reference(inputs, "target")
                ),
                reference,
                encoded.gradient_bytes,
                ResourceBudget(
                    UInt64(len(encoded.gradient_bytes)),
                    UInt32(encoded.gradient_count),
                    UInt64(len(encoded.gradient_bytes)),
                ),
                producer.value(),
                decisions.value(),
            )
            provenance = Optional[RunnerJsonValue](
                graph_snapshot_provenance(snapshot)
            )
        outputs.append(
            RunnerOutputPayload(
                declaration,
                encoded.output_bytes.copy() if declaration.name()
                == "backward_output" else encoded.gradient_bytes.copy(),
            )
        )
    return PreparedGraphArtifacts(outputs^, provenance^)


def _prepare_backward(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: Optional[MojoSnapshotProducerIdentity],
    decisions: Optional[SnapshotConsumedVersions],
    target: Optional[ExecutionTarget],
) raises OperationFailure -> PreparedGraphArtifacts:
    var resolved = resolve_execution_target(request, target)
    if not resolved.is_cpu():
        _ = resolved.resolve_gpu_device(request)
    admit_backward_request_and_inputs(
        request,
        inputs,
        "invalid_backward_request",
        "invalid_backward_input_snapshot",
    )
    if request.verb() != "backward":
        raise _usage("backward_verb_required")
    if Bool(producer) != Bool(decisions):
        raise _usage("backward_producer_and_decision_bindings_must_be_paired")
    var admission = admit_backward(request)
    if admission.has_diagnostic:
        raise _unimplemented("backward_diagnostic_adapter_not_implemented")
    var model = admission.configuration.model_configuration()
    var workload: WorkloadConfiguration
    var execution: ExecutionConfiguration
    try:
        workload = admission.configuration.workload_configuration()
        execution = admission.configuration.execution_configuration()
    except _:
        raise _usage("invalid_backward_execution_configuration")
    var engine = _capture(model, _payload(inputs, "parameters"))
    if admission.has_parameter_report:
        _adopt_forward_parameter_authority(inputs, model, engine)
    var input = decode_tensor_view(
        _payload(inputs, "input"),
        "input",
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
        "fp32",
    )
    var target_view = _target(
        admission.configuration, _payload(inputs, "target")
    )
    var graph_engine = GraphEngine(resolved)
    var encoded = graph_engine.execute_backward(
        request,
        admission.configuration,
        workload,
        execution,
        engine,
        input,
        target_view,
    )
    return publish_backward_outputs(
        request,
        inputs,
        engine,
        _payload_reference(inputs, "input"),
        encoded,
        producer,
        decisions,
        "gradient_snapshot_digest_failed",
    )


def prepare_backward_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Prepare complete graph backward outputs and inline snapshot."""
    return _prepare_backward(
        request, inputs, Optional(producer^), Optional(decisions), target
    )


def prepare_backward(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises OperationFailure -> List[RunnerOutputPayload]:
    """Artifact-only adapter; success reports require snapshot context."""
    return _prepare_backward(
        request,
        inputs,
        Optional[MojoSnapshotProducerIdentity](),
        Optional[SnapshotConsumedVersions](),
        None,
    ).outputs()
