"""Fail-closed ExecutionTarget and single device-generic GraphEngine runner."""

from std.collections import List
from std.sys import has_accelerator
from std.utils import Variant

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import TensorView
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.cpu_compute_backend import CpuComputeBackend
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_engine import ModelLossInput
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
    portable_tensor_payloads,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
    admit_private_max_gpu_execution_shape,
    private_max_gpu_device_selection,
    require_admitted_numeric_route,
)
from kamerton_mojo.runner.graph.model_graph_execution import (
    EncodedBackwardOutputs,
    EncodedForwardOutputs,
    ForwardArtifactSelection,
    loss_input_from_target,
    open_gpu_backend,
    run_model_backward,
    run_model_cached_backward,
    run_model_forward,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _unimplemented,
)
from kamerton_mojo.runner.tensor_artifacts import _unpack_fp32_values
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.tensorpack import TensorRecord


def _cpu_route(request: EngineRequest) raises OperationFailure:
    var execution = request.requested_execution()
    var route = execution.route()
    if (
        route.engine_id() != "mojo"
        or route.backend_id() != "cpu_scalar"
        or route.provider_id() != "project_owned_scalar"
        or route.target_id() != "cpu"
        or route.device_id() != "host_cpu"
        or execution.master_dtype() != "fp32"
        or execution.accumulation_dtype() != "fp32"
        or execution.compute_dtype() != execution.storage_dtype()
        or (
            execution.storage_dtype() != "fp32"
            and execution.storage_dtype() != "bf16"
        )
    ):
        raise _unimplemented(
            "native_process_selected_execution_route_not_implemented"
        )


@fieldwise_init
struct _CpuTarget(Copyable, ImplicitlyCopyable, Movable):
    """Host CPU execution target."""

    pass


@fieldwise_init
struct _MaxGpuTarget(Copyable, ImplicitlyCopyable, Movable):
    """MAX GPU execution target with optional pre-resolved device selection."""

    var selected_device: Optional[PrivateMaxGpuDeviceSelection]


struct ExecutionTarget(Copyable, ImplicitlyCopyable, Movable):
    """Closed CPU or MAX GPU execution target resolved fail-closed from request."""

    var _variant: Variant[_CpuTarget, _MaxGpuTarget]

    def __init__(out self, value: Variant[_CpuTarget, _MaxGpuTarget]):
        self._variant = value

    @staticmethod
    def cpu() -> Self:
        return Self(Variant[_CpuTarget, _MaxGpuTarget](_CpuTarget()))

    @staticmethod
    def max_gpu(
        selected_device: Optional[PrivateMaxGpuDeviceSelection] = None,
    ) -> Self:
        return Self(
            Variant[_CpuTarget, _MaxGpuTarget](_MaxGpuTarget(selected_device))
        )

    @staticmethod
    def from_request(
        request: EngineRequest,
        selected_device: Optional[PrivateMaxGpuDeviceSelection] = None,
    ) raises OperationFailure -> Self:
        var target_id = request.requested_execution().route().target_id()
        if target_id == "cpu":
            return Self.cpu()
        if target_id == "gpu":
            return Self.max_gpu(selected_device)
        raise _unimplemented(
            "unsupported_execution_target:target_id=" + target_id
        )

    def is_cpu(self) -> Bool:
        return self._variant.isa[_CpuTarget]()

    def selected_device(self) -> Optional[PrivateMaxGpuDeviceSelection]:
        if self._variant.isa[_MaxGpuTarget]():
            return self._variant[_MaxGpuTarget].selected_device
        return None

    def admit_route(self, request: EngineRequest) raises OperationFailure:
        if self.is_cpu():
            _cpu_route(request)
            return
        admit_private_max_gpu_execution_shape(request.requested_execution())

    def resolve_gpu_device(
        self, request: EngineRequest
    ) raises OperationFailure -> PrivateMaxGpuDeviceSelection:
        return private_max_gpu_device_selection(request, self.selected_device())


def resolve_execution_target(
    request: EngineRequest, target: Optional[ExecutionTarget]
) raises OperationFailure -> ExecutionTarget:
    if target:
        return target.value()
    return ExecutionTarget.from_request(request)


trait _GraphDispatchOp:
    comptime Output: Movable

    def run[
        Backend: ComputeBackend
    ](
        self,
        var backend: Backend,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        source: InitializedEngine,
    ) raises OperationFailure -> Self.Output:
        ...

    def wrap_target_error(self, error: OperationFailure) -> OperationFailure:
        ...


def _dispatch_target_op[
    Op: _GraphDispatchOp
](
    target: ExecutionTarget,
    request: EngineRequest,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    source: InitializedEngine,
    compute: String,
    op: Op,
) raises OperationFailure -> Op.Output:
    var model = configuration.model_configuration()
    if target.is_cpu():
        if compute == "bf16":
            return op.run(
                CpuComputeBackend[DType.bfloat16](model, workload),
                request,
                configuration,
                workload,
                source,
            )
        return op.run(
            CpuComputeBackend[DType.float32](model, workload),
            request,
            configuration,
            workload,
            source,
        )
    comptime if has_accelerator():
        var device: PrivateMaxGpuDeviceSelection
        try:
            device = target.resolve_gpu_device(request)
        except error:
            raise op.wrap_target_error(error)
        if compute == "bf16":
            var backend: MaxGpuComputeBackend[DType.bfloat16]
            try:
                backend = open_gpu_backend[DType.bfloat16](
                    configuration, workload, device
                )
            except error:
                raise op.wrap_target_error(error)
            return op.run(backend^, request, configuration, workload, source)
        var backend: MaxGpuComputeBackend[DType.float32]
        try:
            backend = open_gpu_backend[DType.float32](
                configuration, workload, device
            )
        except error:
            raise op.wrap_target_error(error)
        return op.run(backend^, request, configuration, workload, source)
    else:
        raise op.wrap_target_error(
            _unimplemented("max_gpu_accelerator_unavailable")
        )


@fieldwise_init
struct _ForwardDispatchOp(Movable, _GraphDispatchOp):
    comptime Output = EncodedForwardOutputs
    var execution: ExecutionConfiguration
    var input_values: List[Float32]
    var loss_input: ModelLossInput
    var selection: ForwardArtifactSelection

    def run[
        Backend: ComputeBackend
    ](
        self,
        var backend: Backend,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        source: InitializedEngine,
    ) raises OperationFailure -> Self.Output:
        return run_model_forward(
            backend^,
            request,
            configuration,
            workload,
            self.execution,
            source,
            self.input_values,
            self.loss_input,
            self.selection,
        )

    def wrap_target_error(self, error: OperationFailure) -> OperationFailure:
        return error


@fieldwise_init
struct _BackwardDispatchOp(Movable, _GraphDispatchOp):
    comptime Output = EncodedBackwardOutputs
    var input_values: List[Float32]
    var loss_input: ModelLossInput

    def run[
        Backend: ComputeBackend
    ](
        self,
        var backend: Backend,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        source: InitializedEngine,
    ) raises OperationFailure -> Self.Output:
        return run_model_backward(
            backend^,
            request,
            configuration,
            workload,
            source,
            self.input_values,
            self.loss_input,
        )

    def wrap_target_error(self, error: OperationFailure) -> OperationFailure:
        return error


@fieldwise_init
struct _CachedBackwardDispatchOp(Movable, _GraphDispatchOp):
    comptime Output = EncodedBackwardOutputs
    var batch_identity: String
    var payloads: List[PortableTensorPayload]
    var loss_input: ModelLossInput

    def run[
        Backend: ComputeBackend
    ](
        self,
        var backend: Backend,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        source: InitializedEngine,
    ) raises OperationFailure -> Self.Output:
        _ = request
        _ = configuration
        return run_model_cached_backward(
            backend^,
            workload,
            source,
            self.batch_identity,
            self.payloads,
            self.loss_input,
        )

    def wrap_target_error(self, error: OperationFailure) -> OperationFailure:
        return error.with_cache_disposition(False)


struct GraphEngine(Movable):
    """Single CPU and MAX GPU runner engine parameterized over ComputeBackend."""

    var _target: ExecutionTarget

    def __init__(out self, target: ExecutionTarget):
        self._target = target

    def execute_forward(
        self,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        execution: ExecutionConfiguration,
        source: InitializedEngine,
        input: TensorView,
        target_view: Optional[TensorView],
        selection: ForwardArtifactSelection,
    ) raises OperationFailure -> EncodedForwardOutputs:
        var compute = require_admitted_numeric_route(
            execution, "forward_numeric_route_not_implemented"
        )
        var input_values = _unpack_fp32_values(input)
        var loss_input = ModelLossInput.none()
        if selection.include_loss:
            loss_input = loss_input_from_target(
                configuration, workload, target_view.value()
            )
        var execution_copy = execution.copy()
        var op = _ForwardDispatchOp(
            execution_copy^, input_values^, loss_input^, selection
        )
        return _dispatch_target_op(
            self._target, request, configuration, workload, source, compute, op
        )

    def execute_backward(
        self,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        execution: ExecutionConfiguration,
        source: InitializedEngine,
        input: TensorView,
        target_view: TensorView,
    ) raises OperationFailure -> EncodedBackwardOutputs:
        var compute = require_admitted_numeric_route(
            execution, "backward_numeric_route_not_implemented"
        )
        var input_values = _unpack_fp32_values(input)
        var loss_input = loss_input_from_target(
            configuration, workload, target_view
        )
        var op = _BackwardDispatchOp(input_values^, loss_input^)
        return _dispatch_target_op(
            self._target, request, configuration, workload, source, compute, op
        )

    def execute_cached_backward(
        self,
        request: EngineRequest,
        configuration: ConfigurationRecord,
        workload: WorkloadConfiguration,
        source: InitializedEngine,
        target_view: TensorView,
        batch_identity: String,
        records: List[TensorRecord],
    ) raises OperationFailure -> EncodedBackwardOutputs:
        var compute = configuration._execution.compute_data_type().identifier()
        var loss_input: ModelLossInput
        var payloads: List[PortableTensorPayload]
        try:
            loss_input = loss_input_from_target(
                configuration, workload, target_view, True
            )
        except error:
            raise error.with_cache_disposition(False)
        try:
            payloads = portable_tensor_payloads(records)
        except error:
            raise OperationFailure(
                1, False, String(error)
            ).with_cache_disposition(False)
        var op = _CachedBackwardDispatchOp(
            batch_identity, payloads^, loss_input^
        )
        return _dispatch_target_op(
            self._target, request, configuration, workload, source, compute, op
        )
