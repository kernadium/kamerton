"""CPU and MAX GPU retained-cache reverse, never rerunning forward."""

from std.collections import List
from kamerton_mojo.configuration import WorkloadConfiguration
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.runner.activation_cache.activation_cache_admission import (
    AuthenticatedActivationCache,
    admit_activation_cache,
)
from kamerton_mojo.runner.backward.backward_preparation import (
    admit_backward_request_and_inputs,
    publish_backward_outputs,
)
from kamerton_mojo.runner.backward.backward_request import (
    BackwardAdmission,
    admit_backward,
)
from kamerton_mojo.runner.dispatch.dispatch_types import RunnerInputPayload
from kamerton_mojo.runner.graph.graph_engine import (
    ExecutionTarget,
    GraphEngine,
    resolve_execution_target,
)
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.device.route_selection import (
    require_admitted_numeric_route,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.tensor_artifacts import _payload, _target
from kamerton_mojo.runner.types import EngineRequest


def _admit_cached_backward(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
) raises OperationFailure -> BackwardAdmission:
    try:
        admit_backward_request_and_inputs(
            request,
            inputs,
            "invalid_cached_backward_request",
            "invalid_cached_backward_input_snapshot",
        )
    except error:
        raise error.with_cache_disposition(False)
    var admission: BackwardAdmission
    try:
        admission = admit_backward(request)
    except error:
        raise error.with_cache_disposition(False)
    if not admission.from_cache:
        raise _usage("cached_backward_verb_required").with_cache_disposition(
            False
        )
    if admission.has_diagnostic:
        raise _unimplemented(
            "cached_backward_diagnostic_adapter_not_implemented"
        ).with_cache_disposition(False)
    try:
        _ = require_admitted_numeric_route(
            admission.configuration._execution,
            "cached_backward_numeric_route_not_implemented",
        )
    except error:
        raise error.with_cache_disposition(False)
    return admission^


def prepare_cached_backward_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    producer: MojoSnapshotProducerIdentity,
    decisions: SnapshotConsumedVersions,
    target: Optional[ExecutionTarget] = None,
) raises OperationFailure -> PreparedGraphArtifacts:
    var resolved: ExecutionTarget
    try:
        resolved = resolve_execution_target(request, target)
        if not resolved.is_cpu():
            _ = resolved.resolve_gpu_device(request)
    except error:
        raise error.with_cache_disposition(False)
    var admission = _admit_cached_backward(request, inputs)
    var target_view: TensorView
    try:
        target_view = _target(
            admission.configuration, _payload(inputs, "target")
        )
    except error:
        raise error.with_cache_disposition(False)
    var workload: WorkloadConfiguration
    try:
        workload = admission.configuration.workload_configuration()
    except _:
        raise _usage(
            "cached_backward_workload_required"
        ).with_cache_disposition(False)
    var prepared: AuthenticatedActivationCache
    try:
        prepared = admit_activation_cache(
            request, admission.configuration, inputs, producer, decisions
        )
    except error:
        raise error.with_cache_disposition(False)
    var graph_engine = GraphEngine(resolved)
    var encoded = graph_engine.execute_cached_backward(
        request,
        admission.configuration,
        workload,
        prepared.engine,
        target_view,
        prepared.original_input.sha256(),
        prepared.records,
    )
    var digest_refusal = String("cached_gradient_digest_failed")
    try:
        return publish_backward_outputs(
            request,
            inputs,
            prepared.engine,
            prepared.original_input,
            encoded,
            Optional(MojoSnapshotProducerIdentity(producer.bytes())),
            Optional(decisions),
            digest_refusal,
        )
    except error:
        raise error.with_cache_disposition(True)
