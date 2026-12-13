"""Device-generic runner forward, backward, and cached-backward execution."""

from std.collections import List

from kamerton_mojo.configuration import (
    ConfigurationRecord,
    ExecutionConfiguration,
    TensorShape,
    WorkloadConfiguration,
)
from kamerton_mojo.data_type import ElementDataType, TensorView
from kamerton_mojo.engine import InitializedEngine
from kamerton_mojo.engine.device_backend import ComputeBackend
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
)
from kamerton_mojo.engine.model_backward_result import ModelBackwardResult
from kamerton_mojo.engine.model_engine import (
    ForwardOutputCapture,
    ModelEngine,
    ModelForwardResult,
    ModelLossInput,
)
from kamerton_mojo.engine.portable.portable_tensor_payload import (
    PortableTensorPayload,
)
from kamerton_mojo.runner.device.route_selection import (
    PrivateMaxGpuDeviceSelection,
)
from kamerton_mojo.runner.operation_failure import (
    OperationFailure,
    _io,
    _model_failure,
)
from kamerton_mojo.runner.tensor_artifacts import (
    _encode_max_forward_view,
    _unpack_target_values,
)
from kamerton_mojo.runner.types import EngineRequest
from kamerton_mojo.tensorpack import (
    ResourceBudget,
    TensorRecord,
    hash_tensor_pack,
    write_tensor_pack,
)
from kamerton_mojo.tensorpack.tensor_view_projection import _record_from_view


@fieldwise_init
struct ForwardArtifactSelection(ImplicitlyCopyable):
    """Explicit artifact selection for forward runner execution."""

    var include_loss: Bool
    var include_cache: Bool


@fieldwise_init
struct EncodedForwardOutputs(Movable):
    var output_bytes: List[UInt8]
    var loss_bytes: List[UInt8]
    var cache_bytes: List[UInt8]
    var cache_sha: String


@fieldwise_init
struct EncodedBackwardOutputs(Movable):
    var output_bytes: List[UInt8]
    var gradient_bytes: List[UInt8]
    var gradient_count: UInt64


def _backward_record(
    name: String,
    bits: List[UInt64],
    dimensions: List[UInt64],
    dtype: String,
) raises -> TensorRecord:
    var element: ElementDataType
    try:
        element = ElementDataType.from_identifier(dtype)
    except _:
        raise Error("backward_record_dtype_refused")
    var shape: TensorShape
    try:
        shape = TensorShape(dimensions.copy())
    except _:
        raise Error("backward_record_shape_refused")
    var view: TensorView
    try:
        view = TensorView.contiguous(bits.copy(), shape.dimensions(), element)
    except _:
        raise Error("backward_record_view_refused")
    try:
        return _record_from_view(name, view)
    except _:
        raise Error("backward_record_projection_refused")


def _write_backward_packs(
    records: List[TensorRecord],
    gradients: List[TensorRecord],
    gradient_count: UInt64,
) raises OperationFailure -> Tuple[List[UInt8], List[UInt8]]:
    try:
        var output_bytes = write_tensor_pack(
            records, ResourceBudget(UInt64.MAX, 2, UInt64.MAX)
        )
        var gradient_bytes = write_tensor_pack(
            gradients,
            ResourceBudget(UInt64.MAX, UInt32(gradient_count), UInt64.MAX),
        )
        return (output_bytes^, gradient_bytes^)
    except _:
        raise _io("backward_output_encoding_failed")


def encode_model_backward_packs(
    reverse: ModelBackwardResult, input_dimensions: List[UInt64]
) raises OperationFailure -> EncodedBackwardOutputs:
    var records = List[TensorRecord]()
    var gradients = List[TensorRecord]()
    try:
        records.append(
            _backward_record(
                "input_gradient",
                reverse.input_gradient_bits,
                input_dimensions,
                reverse.compute_dtype,
            )
        )
        records.append(_backward_record("loss", reverse.loss_bits, [], "fp32"))
        for index in range(len(reverse.gradients)):
            ref entry = reverse.gradients[index]
            gradients.append(
                _backward_record(
                    entry.canonical_name,
                    entry.storage_bits,
                    entry.dimensions,
                    "fp32",
                )
            )
    except _:
        raise _io("backward_record_projection_failed")
    var packed = _write_backward_packs(
        records, gradients, reverse.gradient_count()
    )
    return EncodedBackwardOutputs(
        packed[0].copy(), packed[1].copy(), reverse.gradient_count()
    )


def loss_input_from_target(
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    target_view: TensorView,
    validate_values: Bool = False,
) raises OperationFailure -> ModelLossInput:
    var unpacked = _unpack_target_values(
        configuration, target_view, validate_values
    )
    if workload.matches_loss_identity("mean_squared_error"):
        return ModelLossInput.mse(unpacked[0].copy())
    return ModelLossInput.cross_entropy(unpacked[1].copy())


def open_gpu_backend[
    dtype: DType
](
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    device: PrivateMaxGpuDeviceSelection,
) raises OperationFailure -> MaxGpuComputeBackend[dtype]:
    try:
        return MaxGpuComputeBackend[dtype](
            configuration.model_configuration(),
            workload,
            device.native_ordinal,
            device.native_api,
        )
    except error:
        raise OperationFailure(1, False, String(error))


def run_model_forward[
    Backend: ComputeBackend
](
    var backend: Backend,
    request: EngineRequest,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    execution: ExecutionConfiguration,
    source: InitializedEngine,
    input_values: List[Float32],
    loss_input: ModelLossInput,
    selection: ForwardArtifactSelection,
) raises OperationFailure -> EncodedForwardOutputs:
    var result: ModelForwardResult
    var cache_bytes = List[UInt8]()
    try:
        var engine = ModelEngine[Backend](backend^, source, workload)
        result = engine.execute_forward(
            input_values, request.request_id(), loss_input
        )
        if selection.include_cache:
            cache_bytes = engine.export_activation_cache(execution)
    except error:
        raise _model_failure(error)
    var model = configuration.model_configuration()
    var output_bytes = _encode_max_forward_view(
        "output",
        result.output_bits.copy(),
        [UInt64(workload.batch_size()), UInt64(model.output_width())],
        result.storage_dtype,
    )
    var loss_bytes = List[UInt8]()
    if selection.include_loss:
        loss_bytes = _encode_max_forward_view(
            "loss", result.loss_bits.copy(), [], "fp32"
        )
    var cache_sha = String("")
    if selection.include_cache:
        try:
            cache_sha = hash_tensor_pack(cache_bytes)
        except _:
            raise _io("forward_cache_digest_failed")
    return EncodedForwardOutputs(
        output_bytes^, loss_bytes^, cache_bytes^, cache_sha
    )


def run_model_backward[
    Backend: ComputeBackend
](
    var backend: Backend,
    request: EngineRequest,
    configuration: ConfigurationRecord,
    workload: WorkloadConfiguration,
    source: InitializedEngine,
    input_values: List[Float32],
    loss_input: ModelLossInput,
) raises OperationFailure -> EncodedBackwardOutputs:
    var reverse: ModelBackwardResult
    var engine_generation: String
    try:
        var engine = ModelEngine[Backend](backend^, source, workload)
        _ = engine.execute_forward(
            input_values,
            request.request_id(),
            loss_input,
            ForwardOutputCapture.omit(),
        )
        reverse = engine.execute_backward(request.request_id())
        engine_generation = engine.parameter_generation_id()
    except error:
        raise _model_failure(error)
    if (
        reverse.parameter_generation_id != source.parameter_generation_id()
        or reverse.batch_identity != request.request_id()
        or engine_generation != source.parameter_generation_id()
    ):
        raise OperationFailure(1, False, "backward_source_identity_mismatch")
    var model = configuration.model_configuration()
    return encode_model_backward_packs(
        reverse,
        [UInt64(workload.batch_size()), UInt64(model.input_width())],
    )


def run_model_cached_backward[
    Backend: ComputeBackend
](
    var backend: Backend,
    workload: WorkloadConfiguration,
    source: InitializedEngine,
    batch_identity: String,
    payloads: List[PortableTensorPayload],
    loss_input: ModelLossInput,
) raises OperationFailure -> EncodedBackwardOutputs:
    var engine: ModelEngine[Backend]
    try:
        engine = ModelEngine[Backend](backend^, source, workload)
        engine.restore_activation_cache(payloads, batch_identity, loss_input)
    except error:
        raise _model_failure(error).with_cache_disposition(False)
    var reverse: ModelBackwardResult
    try:
        reverse = engine.execute_backward(batch_identity)
    except error:
        raise _model_failure(error).with_cache_disposition(
            not engine.has_forward_cache()
        )
    if (
        reverse.parameter_generation_id != source.parameter_generation_id()
        or reverse.batch_identity != batch_identity
    ):
        raise OperationFailure(
            1, False, "cached_backward_source_identity_mismatch"
        ).with_cache_disposition(True)
    var model = source.model_configuration()
    var dimensions: List[UInt64] = [
        UInt64(len(reverse.input_gradient_bits)) // UInt64(model.input_width()),
        UInt64(model.input_width()),
    ]
    try:
        return encode_model_backward_packs(reverse, dimensions)
    except error:
        raise error.with_cache_disposition(True)
