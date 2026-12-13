"""Single device-generic ModelEngine shared across CPU and MAX GPU."""

from std.collections import List
from std.memory import Pointer

from kamerton_mojo.configuration import (
    ExecutionConfiguration,
    ModelConfiguration,
    WorkloadConfiguration,
)
from kamerton_mojo.engine.activation_cache_identity import (
    _is_bounded_identity,
)
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelExecutionFailure,
    ModelForwardGeometry,
)
from kamerton_mojo.engine.initialization import InitializedEngine
from kamerton_mojo.engine.model_backward import execute_model_backward_buffers
from kamerton_mojo.engine.model_backward_result import (
    ModelBackwardBuffers,
    ModelBackwardResult,
    download_compute_checked,
    download_f32_checked,
    materialize_model_backward_result,
)
from kamerton_mojo.engine.model_cache_restore import restore_model_forward_cache
from kamerton_mojo.engine.model_forward_cache import (
    ModelForwardCache,
    ModelLossCache,
    export_model_activation_cache,
)
from kamerton_mojo.engine.model_forward_port import (
    ForwardOutputCapture,
    ModelForwardPort,
    ModelLossInput,
    validate_forward_inputs,
    validate_loss_input,
)
from kamerton_mojo.engine.model_parameters import (
    ModelParameters,
    capture_terminal_model_parameters,
    load_master_parameters,
    prepare_compute_parameters,
)
from kamerton_mojo.engine.model_program.model_forward_program import (
    execute_graph_forward,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)


@fieldwise_init
struct ModelBackwardOutput[Backend: ComputeBackend](Movable):
    """Consumed activation cache paired with resident device gradient buffers."""

    var cache: ModelForwardCache[Self.Backend]
    var buffers: ModelBackwardBuffers[Self.Backend]


@fieldwise_init
struct ModelForwardResult(Movable):
    """Materialized forward output and optional scalar loss across backends."""

    var output_bits: List[UInt64]
    var loss_bits: List[UInt64]
    var parameter_generation_id: String
    var batch_identity: String
    var loss_identity: String
    var storage_dtype: String


def _evaluate_loss[
    Backend: ComputeBackend
](
    mut backend: Backend,
    workload: WorkloadConfiguration,
    geometry: ModelForwardGeometry,
    mut output: Backend.Compute,
    loss_input: ModelLossInput,
    mut status: Backend.I32,
    mut upload_sources: List[Backend.F32],
) raises ModelExecutionFailure -> ModelLossCache[Backend]:
    validate_loss_input(workload, geometry, loss_input)
    if loss_input.is_none():
        return ModelLossCache[Backend].absent()
    if workload.matches_loss_identity("mean_squared_error"):
        try:
            var target_f32 = backend.upload_f32(loss_input._mse_targets)
            var target_compute = backend.alloc_compute(geometry.output_count())
            backend.prepare_compute_from_f32(target_f32, target_compute, status)
            upload_sources.append(target_f32^)
            var loss = backend.alloc_f32(1)
            backend.mse_loss_forward(
                output, target_compute, loss, geometry.output_count(), status
            )
            return ModelLossCache[Backend].for_mse(loss^, target_compute^)
        except error:
            raise ModelExecutionFailure.execution(String(error))
    try:
        var class_buf = backend.upload_u32(loss_input._class_indices)
        var softmax_prob = backend.alloc_f32(geometry.output_count())
        var loss = backend.alloc_f32(1)
        backend.cross_entropy_loss_forward(
            output,
            class_buf,
            softmax_prob,
            loss,
            geometry.output_dims(),
            status,
        )
        return ModelLossCache[Backend].for_cross_entropy(
            loss^, softmax_prob^, class_buf^
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))


def _check_backend_status[
    Backend: ComputeBackend
](mut backend: Backend, mut status: Backend.I32) raises ModelExecutionFailure:
    var code: Int32
    try:
        code = backend.read_status(status)
    except error:
        raise ModelExecutionFailure.execution(String(error))
    if code != 0:
        raise ModelExecutionFailure.from_status(code)


def _prepare_forward_input[
    Backend: ComputeBackend
](
    mut backend: Backend,
    input_values: List[Float32],
    expected_count: Int,
    mut status: Backend.I32,
    mut upload_sources: List[Backend.F32],
) raises ModelExecutionFailure -> Backend.Compute:
    try:
        backend.reset_status(status)
        var input_f32 = backend.upload_f32(input_values)
        var input_compute = backend.alloc_compute(expected_count)
        backend.prepare_compute_from_f32(input_f32, input_compute, status)
        upload_sources.append(input_f32^)
        return input_compute^
    except error:
        raise ModelExecutionFailure.execution(String(error))


def _capture_forward_bits[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut output_buf: Backend.Compute,
    mut loss_cache: ModelLossCache[Backend],
    output_capture: ForwardOutputCapture,
) raises ModelExecutionFailure -> Tuple[List[UInt64], List[UInt64]]:
    var output_bits = List[UInt64]()
    if output_capture.should_capture():
        output_bits = download_compute_checked(backend, output_buf)
    var loss_bits = List[UInt64]()
    if loss_cache.loss and output_capture.capture_loss():
        loss_bits = download_f32_checked(backend, loss_cache.loss.value())
    return (output_bits^, loss_bits^)


def _run_backward_buffers[
    Backend: ComputeBackend
](
    mut backend: Backend,
    model: ModelConfiguration,
    workload: WorkloadConfiguration,
    mut compute_parameters: ModelParameters[Backend.Compute],
    mut cache: ModelForwardCache[Backend],
    pending_loss: ModelLossInput,
    mut status: Backend.I32,
) raises ModelExecutionFailure -> ModelBackwardBuffers[Backend]:
    var geometry = ModelForwardGeometry.from_model(
        model, Int(workload.batch_size())
    )
    var upload_sources = List[Backend.F32](capacity=1)
    if not pending_loss.is_none():
        try:
            backend.reset_status(status)
        except error:
            raise ModelExecutionFailure.execution(String(error))
        cache.loss_cache = _evaluate_loss(
            backend,
            workload,
            geometry,
            cache.output,
            pending_loss,
            status,
            upload_sources,
        )
        _check_backend_status(backend, status)
        _ = upload_sources^
    var buffers: ModelBackwardBuffers[Backend]
    if cache.restored_compute_parameters:
        var restored = cache.restored_compute_parameters.take()
        buffers = execute_model_backward_buffers(
            backend, model, geometry, restored, cache, status
        )
        _check_backend_status(backend, status)
        _ = restored^
        return buffers^
    buffers = execute_model_backward_buffers(
        backend, model, geometry, compute_parameters, cache, status
    )
    _check_backend_status(backend, status)
    return buffers^


def _require_parameter_fingerprint(
    fingerprint: String,
) raises ModelExecutionFailure:
    if fingerprint.byte_length() == 0:
        raise ModelExecutionFailure.execution(
            "model_engine:parameter_fingerprint_deferred"
        )


def _prepare_checked_compute_parameters[
    Backend: ComputeBackend
](
    mut backend: Backend,
    mut masters: ModelParameters[Backend.F32],
    output_bias: Bool,
    mut status: Backend.I32,
) raises ModelExecutionFailure -> ModelParameters[Backend.Compute]:
    var next_compute: ModelParameters[Backend.Compute]
    try:
        backend.reset_status(status)
        next_compute = prepare_compute_parameters(
            backend, masters, output_bias, status
        )
    except error:
        raise ModelExecutionFailure.execution(String(error))
    _check_backend_status(backend, status)
    return next_compute^


struct ModelEngine[Backend: ComputeBackend](Movable):
    """Single GRAPH-001 forward, activation-cache, and reverse engine over Backend."""

    var _backend: Self.Backend
    var _masters: ModelParameters[Self.Backend.F32]
    var _compute_parameters: ModelParameters[Self.Backend.Compute]
    var _model: ModelConfiguration
    var _workload: WorkloadConfiguration
    var _parameter_generation_id: String
    var _parameter_fingerprint_sha256: String
    var _known_parameter_seed: Optional[UInt64]
    var _status: Self.Backend.I32
    var _forward_cache: Optional[ModelForwardCache[Self.Backend]]
    var _pending_loss_input: ModelLossInput

    def __init__(
        out self,
        var backend: Self.Backend,
        source: InitializedEngine,
        workload: WorkloadConfiguration,
    ) raises ModelExecutionFailure:
        var model = source.model_configuration()
        var masters = load_master_parameters(backend, source)
        var status: Self.Backend.I32
        try:
            status = backend.alloc_i32(1)
        except error:
            raise ModelExecutionFailure.execution(String(error))
        var compute_params = _prepare_checked_compute_parameters(
            backend, masters, model.output_bias(), status
        )
        var seed = Optional[UInt64]()
        if source._initialization_input:
            seed = Optional(
                source._initialization_input.value().parameter_seed()
            )
        self._backend = backend^
        self._masters = masters^
        self._compute_parameters = compute_params^
        self._model = model
        self._workload = workload
        self._parameter_generation_id = source.parameter_generation_id()
        self._parameter_fingerprint_sha256 = (
            source.parameter_fingerprint_sha256()
        )
        self._known_parameter_seed = seed
        self._status = status^
        self._forward_cache = Optional[ModelForwardCache[Self.Backend]]()
        self._pending_loss_input = ModelLossInput.none()

    def has_forward_cache(self) -> Bool:
        return Bool(self._forward_cache)

    def has_parameter_seed(self) -> Bool:
        return Bool(self._known_parameter_seed)

    def parameter_seed(self) -> UInt64:
        return self._known_parameter_seed.value()

    def parameter_generation_id(self) -> String:
        return self._parameter_generation_id

    def has_parameter_fingerprint(self) -> Bool:
        return self._parameter_fingerprint_sha256.byte_length() > 0

    def parameter_fingerprint_sha256(self) -> String:
        return self._parameter_fingerprint_sha256

    def set_parameter_fingerprint_sha256(mut self, fingerprint: String):
        self._parameter_fingerprint_sha256 = fingerprint

    def model_configuration(self) -> ModelConfiguration:
        return self._model

    def workload_configuration(self) -> WorkloadConfiguration:
        return self._workload

    def storage_dtype_identifier(self) -> String:
        return self._backend.storage_dtype_identifier()

    def execute_forward(
        mut self,
        input_values: List[Float32],
        batch_identity: String,
        loss_input: ModelLossInput,
        output_capture: ForwardOutputCapture = ForwardOutputCapture.capture(),
    ) raises ModelExecutionFailure -> ModelForwardResult:
        if self.has_forward_cache():
            raise ModelExecutionFailure.execution(
                "model_engine:stale_or_missing_cache"
            )
        var geometry = ModelForwardGeometry.from_model(
            self._model, Int(self._workload.batch_size())
        )
        validate_forward_inputs(
            self._workload, geometry, input_values, batch_identity, loss_input
        )
        var upload_sources = List[Self.Backend.F32](capacity=2)
        var input_compute = _prepare_forward_input(
            self._backend,
            input_values,
            geometry.input_count(),
            self._status,
            upload_sources,
        )
        var block_count = Int(self._model.block_count())
        var port = ModelForwardPort[Self.Backend](
            Pointer(to=self._backend),
            Pointer(to=self._compute_parameters),
            Pointer(to=self._status),
            geometry,
            block_count,
            input_compute^,
        )
        try:
            execute_graph_forward(port, block_count, self._model.output_bias())
        except error:
            raise ModelExecutionFailure.execution(String(error))
        var output_buf = port.output.take()
        var loss_cache = _evaluate_loss(
            self._backend,
            self._workload,
            geometry,
            output_buf,
            loss_input,
            self._status,
            upload_sources,
        )
        _check_backend_status(self._backend, self._status)
        _ = upload_sources^
        var captured = _capture_forward_bits(
            self._backend, output_buf, loss_cache, output_capture
        )
        var loss_id = loss_cache.loss_identity
        self._forward_cache = Optional(
            port
            ^.into_cache(
                self._parameter_generation_id,
                batch_identity,
                output_buf^,
                loss_cache^,
            )
        )
        self._pending_loss_input = ModelLossInput.none()
        return ModelForwardResult(
            captured[0].copy(),
            captured[1].copy(),
            self._parameter_generation_id,
            batch_identity,
            loss_id,
            self._backend.storage_dtype_identifier(),
        )

    def export_activation_cache(
        mut self, execution: ExecutionConfiguration
    ) raises ModelExecutionFailure -> List[UInt8]:
        _require_parameter_fingerprint(self._parameter_fingerprint_sha256)
        if not self.has_forward_cache():
            raise ModelExecutionFailure.execution(
                "model_engine:stale_or_missing_cache"
            )
        var cache = self._forward_cache.take()
        var bytes: List[UInt8]
        try:
            bytes = export_model_activation_cache(
                self._backend,
                self._model,
                self._workload,
                execution,
                self._compute_parameters,
                cache,
                self._parameter_generation_id,
                self._parameter_fingerprint_sha256,
            )
        except error:
            self._forward_cache = Optional(cache^)
            raise error
        self._forward_cache = Optional(cache^)
        return bytes^

    def restore_activation_cache(
        mut self,
        records: List[PortableTensorPayload],
        batch_identity: String,
        loss_input: ModelLossInput,
    ) raises ModelExecutionFailure:
        if self.has_forward_cache():
            raise ModelExecutionFailure.execution(
                "model_engine:stale_or_missing_cache"
            )
        if not _is_bounded_identity(batch_identity):
            raise ModelExecutionFailure.usage(
                "model_engine:invalid_batch_identity"
            )
        var geometry = ModelForwardGeometry.from_model(
            self._model, Int(self._workload.batch_size())
        )
        validate_loss_input(self._workload, geometry, loss_input)
        var cache: ModelForwardCache[Self.Backend]
        try:
            self._backend.reset_status(self._status)
            cache = restore_model_forward_cache(
                self._backend,
                self._model,
                geometry,
                records,
                self._parameter_generation_id,
                batch_identity,
                ModelLossCache[Self.Backend].absent(),
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
        self._forward_cache = Optional(cache^)
        self._pending_loss_input = loss_input.copy()

    def execute_backward_buffers(
        mut self, batch_identity: String
    ) raises ModelExecutionFailure -> ModelBackwardOutput[Self.Backend]:
        if not self.has_forward_cache():
            raise ModelExecutionFailure.execution(
                "model_engine:stale_or_missing_cache"
            )
        if (
            self._forward_cache.value().batch_identity != batch_identity
            or self._forward_cache.value().parameter_generation_id
            != self._parameter_generation_id
        ):
            raise ModelExecutionFailure.execution(
                "model_engine:stale_or_missing_cache"
            )
        var cache = self._forward_cache.take()
        var pending_loss = self._pending_loss_input.copy()
        self._pending_loss_input = ModelLossInput.none()
        var buffers = _run_backward_buffers(
            self._backend,
            self._model,
            self._workload,
            self._compute_parameters,
            cache,
            pending_loss,
            self._status,
        )
        return ModelBackwardOutput[Self.Backend](cache^, buffers^)

    def execute_backward(
        mut self, batch_identity: String
    ) raises ModelExecutionFailure -> ModelBackwardResult:
        var computed = self.execute_backward_buffers(batch_identity)
        return materialize_model_backward_result(
            self._backend,
            self._model,
            computed.cache,
            computed.buffers,
            self._status,
        )

    def materialize_backward(
        mut self,
        mut cache: ModelForwardCache[Self.Backend],
        mut buffers: ModelBackwardBuffers[Self.Backend],
    ) raises ModelExecutionFailure -> ModelBackwardResult:
        return materialize_model_backward_result(
            self._backend, self._model, cache, buffers, self._status
        )

    def adopt_updated_masters(
        mut self,
        var next_masters: ModelParameters[Self.Backend.F32],
        next_generation: String,
        next_fingerprint: String = "",
    ) raises ModelExecutionFailure:
        var next_compute = _prepare_checked_compute_parameters(
            self._backend, next_masters, self._model.output_bias(), self._status
        )
        self._masters = next_masters^
        self._compute_parameters = next_compute^
        self._parameter_generation_id = next_generation
        self._parameter_fingerprint_sha256 = next_fingerprint

    def capture_terminal_parameters(
        mut self,
    ) raises ModelExecutionFailure -> InitializedEngine:
        _require_parameter_fingerprint(self._parameter_fingerprint_sha256)
        try:
            return capture_terminal_model_parameters(
                self._backend,
                self._model,
                self._masters,
                self._parameter_generation_id,
                self._parameter_fingerprint_sha256,
                self._known_parameter_seed,
            )
        except error:
            raise ModelExecutionFailure.execution(String(error))
