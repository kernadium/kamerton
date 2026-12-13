"""CPU and MAX GPU 9-operation runner dispatch."""

from std.collections import List
from std.sys import has_accelerator

from kamerton_mojo.configuration import ConfigurationRecord
from kamerton_mojo.runner.backward.backward_preparation import (
    prepare_backward_artifacts,
)
from kamerton_mojo.runner.cache_dump_preparation import (
    prepare_cache_dump_artifacts,
)
from kamerton_mojo.runner.cached_backward_preparation import (
    prepare_cached_backward_artifacts,
)
from kamerton_mojo.runner.configuration_admission import _admit_configuration
from kamerton_mojo.runner.dispatch.dispatch_types import (
    DispatchRoute,
    RunnerInputPayload,
)
from kamerton_mojo.runner.forward.forward_preparation import (
    prepare_forward_artifacts,
)
from kamerton_mojo.runner.graph.graph_engine import ExecutionTarget
from kamerton_mojo.runner.graph.graph_preparation_types import (
    PreparedGraphArtifacts,
)
from kamerton_mojo.runner.initialization.initialization import (
    prepare_initialization_artifacts,
)
from kamerton_mojo.runner.device.visibility_mapping import (
    PrivateMaxGpuVisibilityMapping,
    capture_private_max_gpu_visibility_mapping,
    require_current_private_max_gpu_visibility,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _unimplemented,
    _usage,
)
from kamerton_mojo.runner.optimizer.optimizer_preparation import (
    prepare_optimizer_artifacts,
)
from kamerton_mojo.runner.request.request_identity import (
    _authenticate_request_identity,
)
from kamerton_mojo.runner.request.request_semantics import (
    _admit_dispatch_semantics,
    _authenticate_inputs,
    _validate_generic_request,
)
from kamerton_mojo.runner.reset.reset_preparation import (
    prepare_reset_artifacts,
)
from kamerton_mojo.runner.snapshot.snapshot_consumed_versions import (
    SnapshotConsumedVersions,
)
from kamerton_mojo.runner.snapshot.snapshot_producer_identity import (
    MojoSnapshotProducerIdentity,
)
from kamerton_mojo.runner.train.train_preparation import (
    prepare_train_artifacts,
)
from kamerton_mojo.runner.train.training_step_preparation import (
    prepare_training_step_artifacts,
)
from kamerton_mojo.runner.types import EngineRequest


def _require_snapshot_producer(
    producer: Optional[MojoSnapshotProducerIdentity],
) raises OperationFailure -> MojoSnapshotProducerIdentity:
    if not producer:
        raise _unimplemented("snapshot_requires_actual_producer")
    return MojoSnapshotProducerIdentity(producer.value().bytes())


def _admit_operation_route(
    request: EngineRequest, inputs: List[RunnerInputPayload]
) raises OperationFailure -> DispatchRoute:
    var route: DispatchRoute
    try:
        _ = _authenticate_request_identity(request)
        route = _admit_dispatch_semantics(request, inputs)
    except error:
        var failure = OperationFailure(
            error.exit_code(), False, error.identifier()
        )
        if request.verb() == "backward-from-cache":
            raise failure.with_cache_disposition(False)
        raise failure
    if (
        route == DispatchRoute.capabilities
        or route == DispatchRoute.selftest
        or route == DispatchRoute.inspect
    ):
        raise _unimplemented(
            "public_evidence_or_diagnostic_route_not_implemented"
        )
    return route


def _prepare_initialization_for_target(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    target: ExecutionTarget,
) raises OperationFailure -> PreparedGraphArtifacts:
    if not target.is_cpu():
        _ = target.resolve_gpu_device(request)
    try:
        _ = _authenticate_request_identity(request)
        _validate_generic_request(request)
    except _:
        raise _usage("invalid_initialization_request")
    try:
        _authenticate_inputs(request, inputs)
    except _:
        raise _io("invalid_initialization_input_snapshot")
    var route: DispatchRoute
    try:
        route = _admit_dispatch_semantics(request, inputs)
    except _:
        raise _usage("invalid_initialization_shape")
    if route != DispatchRoute.initialize:
        raise _usage("initialization_verb_required")
    var configuration: ConfigurationRecord
    try:
        configuration = _admit_configuration(request)
    except error:
        raise OperationFailure(error.exit_code(), False, error.identifier())
    return prepare_initialization_artifacts(request, inputs, configuration)


def _raise_with_cache_disposition(
    route: DispatchRoute,
    error: OperationFailure,
    consumed: Bool,
) raises OperationFailure:
    if route == DispatchRoute.backward_from_cache and (
        consumed or error.cache_disposition() == 0
    ):
        raise error.with_cache_disposition(consumed)
    raise error


def _dispatch_state_or_update_route(
    route: DispatchRoute,
    target: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var producer: Optional[MojoSnapshotProducerIdentity],
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> PreparedGraphArtifacts:
    if route == DispatchRoute.initialize:
        return _prepare_initialization_for_target(request, inputs, target)
    if route == DispatchRoute.dump_activations:
        if not target.is_cpu():
            _ = target.resolve_gpu_device(request)
        return prepare_cache_dump_artifacts(
            request, inputs, _require_snapshot_producer(producer), decisions
        )
    if route == DispatchRoute.reset_neurons:
        return prepare_reset_artifacts(request, inputs, Optional(target))
    if route == DispatchRoute.apply_optimizer:
        return prepare_optimizer_artifacts(
            request,
            inputs,
            _require_snapshot_producer(producer),
            decisions,
            Optional(target),
        )
    if route == DispatchRoute.train_step:
        return prepare_training_step_artifacts(
            request,
            inputs,
            _require_snapshot_producer(producer),
            decisions,
            Optional(target),
        )
    if route == DispatchRoute.train:
        return prepare_train_artifacts(request, inputs, Optional(target))
    raise _unimplemented("native_process_ordinary_route_not_implemented")


def _dispatch_operation_route(
    route: DispatchRoute,
    target: ExecutionTarget,
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var producer: Optional[MojoSnapshotProducerIdentity],
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> PreparedGraphArtifacts:
    if route == DispatchRoute.forward:
        return prepare_forward_artifacts(
            request,
            inputs,
            producer,
            Optional(decisions),
            Optional(target),
        )
    if route == DispatchRoute.backward:
        return prepare_backward_artifacts(
            request,
            inputs,
            _require_snapshot_producer(producer),
            decisions,
            Optional(target),
        )
    if route == DispatchRoute.backward_from_cache:
        return prepare_cached_backward_artifacts(
            request,
            inputs,
            _require_snapshot_producer(producer),
            decisions,
            Optional(target),
        )
    return _dispatch_state_or_update_route(
        route, target, request, inputs, producer^, decisions
    )


def _capture_gpu_visibility_mapping(
    request: EngineRequest,
    route: DispatchRoute,
) raises OperationFailure -> PrivateMaxGpuVisibilityMapping:
    comptime if has_accelerator():
        try:
            return capture_private_max_gpu_visibility_mapping(request)
        except error:
            _raise_with_cache_disposition(route, error, False)
            raise error
    else:
        _raise_with_cache_disposition(
            route,
            _unimplemented("max_gpu_accelerator_unavailable"),
            False,
        )
        raise _unimplemented("max_gpu_accelerator_unavailable")


def _verify_gpu_visibility_mapping(
    mapping: Optional[PrivateMaxGpuVisibilityMapping],
    request: EngineRequest,
    route: DispatchRoute,
) raises OperationFailure:
    if not mapping:
        return
    comptime if has_accelerator():
        try:
            require_current_private_max_gpu_visibility(mapping.value(), request)
        except error:
            _raise_with_cache_disposition(route, error, True)


def prepare_operation_artifacts(
    request: EngineRequest,
    inputs: List[RunnerInputPayload],
    var producer: Optional[MojoSnapshotProducerIdentity],
    decisions: SnapshotConsumedVersions,
) raises OperationFailure -> PreparedGraphArtifacts:
    """Admit route and fail-closed ExecutionTarget, execute once, and return artifacts."""
    var route = _admit_operation_route(request, inputs)
    var target: ExecutionTarget
    try:
        target = ExecutionTarget.from_request(request)
        target.admit_route(request)
    except error:
        _raise_with_cache_disposition(route, error, False)
        raise error
    var mapping = Optional[PrivateMaxGpuVisibilityMapping]()
    if not target.is_cpu():
        var captured = _capture_gpu_visibility_mapping(request, route)
        target = ExecutionTarget.max_gpu(Optional(captured.selection))
        mapping = captured^
    var prepared: PreparedGraphArtifacts
    try:
        prepared = _dispatch_operation_route(
            route, target, request, inputs, producer^, decisions
        )
    except error:
        _raise_with_cache_disposition(route, error, False)
        raise error
    _verify_gpu_visibility_mapping(mapping, request, route)
    return prepared^
