"""Device-generic reverse result types and canonical gradient materialization."""

from std.collections import List

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    plan_parameter_shapes,
)
from kamerton_mojo.engine.device_backend import (
    ComputeBackend,
    ModelExecutionFailure,
)
from kamerton_mojo.engine.model_forward_cache import ModelForwardCache


struct ModelGradientBuffer[Backend: ComputeBackend](Movable):
    """One device-resident FP32 parameter gradient buffer."""

    var canonical_name: String
    var dimensions: List[UInt64]
    var values: Self.Backend.F32

    def __init__(
        out self,
        canonical_name: String,
        dimensions: List[UInt64],
        var values: Self.Backend.F32,
    ):
        self.canonical_name = canonical_name
        self.dimensions = dimensions.copy()
        self.values = values^


@fieldwise_init
struct ModelGradientObservation(Copyable, Movable):
    """Canonical materialized FP32 storage bits for one parameter gradient."""

    var canonical_name: String
    var dimensions: List[UInt64]
    var storage_bits: List[UInt64]


@fieldwise_init
struct ModelBackwardResult(Movable):
    """Materialized reverse result shared across CPU and MAX GPU runners."""

    var loss_bits: List[UInt64]
    var input_gradient_bits: List[UInt64]
    var gradients: List[ModelGradientObservation]
    var parameter_generation_id: String
    var batch_identity: String
    var loss_identity: String
    var compute_dtype: String

    def gradient_count(self) -> UInt64:
        return UInt64(len(self.gradients))


struct ModelBackwardBuffers[Backend: ComputeBackend](Movable):
    """Device-resident backward outputs retained until synchronization or optimizer."""

    var input_gradient: Self.Backend.Compute
    var parameter_gradients: List[ModelGradientBuffer[Self.Backend]]
    var intermediates: List[Self.Backend.Compute]

    def __init__(
        out self,
        var input_gradient: Self.Backend.Compute,
        var parameter_gradients: List[ModelGradientBuffer[Self.Backend]],
        var intermediates: List[Self.Backend.Compute],
    ):
        self.input_gradient = input_gradient^
        self.parameter_gradients = parameter_gradients^
        self.intermediates = intermediates^


def download_f32_checked[
    Backend: ComputeBackend
](
    mut backend: Backend, mut buf: Backend.F32
) raises ModelExecutionFailure -> List[UInt64]:
    try:
        return backend.download_f32_bits(buf)
    except error:
        var text = String(error)
        if text == "storage_bytes:non_finite":
            raise ModelExecutionFailure.non_finite()
        raise ModelExecutionFailure.execution(text)


def download_compute_checked[
    Backend: ComputeBackend
](
    mut backend: Backend, mut buf: Backend.Compute
) raises ModelExecutionFailure -> List[UInt64]:
    try:
        return backend.download_compute_bits(buf)
    except error:
        var text = String(error)
        if text == "storage_bytes:non_finite":
            raise ModelExecutionFailure.non_finite()
        raise ModelExecutionFailure.execution(text)


def _find_gradient_buffer[
    Backend: ComputeBackend
](
    gradients: List[ModelGradientBuffer[Backend]],
    canonical_name: String,
    expected_dims: List[UInt64],
) raises ModelExecutionFailure -> Int:
    var matched = -1
    for idx in range(len(gradients)):
        if gradients[idx].canonical_name == canonical_name:
            if matched != -1:
                raise ModelExecutionFailure.execution(
                    "model_backward:gradient_inventory_mismatch"
                )
            matched = idx
    if matched == -1 or gradients[matched].dimensions != expected_dims:
        raise ModelExecutionFailure.execution(
            "model_backward:gradient_inventory_mismatch"
        )
    return matched


def _parameter_plan_checked(
    model: ModelConfiguration,
) raises ModelExecutionFailure -> ParameterShapePlan:
    try:
        return plan_parameter_shapes(model)
    except _:
        raise ModelExecutionFailure.execution(
            "model_backward:gradient_inventory_mismatch"
        )


def _descriptor_and_dims(
    plan: ParameterShapePlan, param_index: Int
) raises ModelExecutionFailure -> Tuple[String, List[UInt64]]:
    try:
        var descriptor: ParameterShapeDescriptor = plan.descriptor_at(
            Int64(param_index)
        )
        return (descriptor.canonical_name(), descriptor.shape().dimensions())
    except _:
        raise ModelExecutionFailure.execution(
            "model_backward:gradient_inventory_mismatch"
        )


def materialize_model_backward_result[
    Backend: ComputeBackend
](
    mut backend: Backend,
    model: ModelConfiguration,
    mut cache: ModelForwardCache[Backend],
    mut buffers: ModelBackwardBuffers[Backend],
    mut status: Backend.I32,
) raises ModelExecutionFailure -> ModelBackwardResult:
    """Synchronize, verify status/inventory, and download canonical backward bits."""
    var status_code: Int32
    try:
        status_code = backend.read_status(status)
    except error:
        raise ModelExecutionFailure.execution(String(error))
    if status_code != 0:
        raise ModelExecutionFailure.from_status(status_code)
    var plan = _parameter_plan_checked(model)
    var count = Int(plan.descriptor_count())
    if len(buffers.parameter_gradients) != count:
        raise ModelExecutionFailure.execution(
            "model_backward:gradient_inventory_mismatch"
        )
    var loss_bits = download_f32_checked(backend, cache.loss_cache.loss.value())
    var input_bits = download_compute_checked(backend, buffers.input_gradient)
    var observations = List[ModelGradientObservation](capacity=count)
    for param_index in range(count):
        var info = _descriptor_and_dims(plan, param_index)
        var matched = _find_gradient_buffer(
            buffers.parameter_gradients, info[0], info[1]
        )
        var bits = download_f32_checked(
            backend, buffers.parameter_gradients[matched].values
        )
        observations.append(
            ModelGradientObservation(info[0], info[1].copy(), bits^)
        )
    return ModelBackwardResult(
        loss_bits^,
        input_bits^,
        observations^,
        cache.parameter_generation_id,
        cache.batch_identity,
        cache.loss_cache.loss_identity,
        backend.storage_dtype_identifier(),
    )
