"""Resident reverse metadata, same-route repetition and literal derivative KATs.

Repeat checks do not establish independent numerical accuracy (NoEvidence).
"""

from std.math import isfinite
from std.memory import bitcast
from std.testing import assert_equal

from kamerton_mojo.configuration import (
    ModelConfiguration,
    ParameterShapeDescriptor,
    ParameterShapePlan,
    TensorShape,
    plan_parameter_shapes,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backward_launch import (
    enqueue_max_gpu_cross_entropy_backward,
    enqueue_max_gpu_swiglu_backward,
)
from kamerton_mojo.engine.max_gpu.max_gpu_capability_query import (
    open_max_gpu_device_context,
)
from kamerton_mojo.engine.max_gpu.max_gpu_compute_backend import (
    MaxGpuComputeBackend,
    max_gpu_device_identity,
)
from tests.max_gpu.max_gpu_host_buffer_support import (
    _bfloat16_result_storage_bits,
    _copy_bfloat16_bits_to_host_buffer,
)
from kamerton_mojo.engine.model_backward_result import ModelBackwardResult
from kamerton_mojo.engine.model_engine import ModelEngine
from tests.graph.graph_forward_support import _initialize, _workload
from tests.max_gpu.full_graph.max_gpu_full_graph_support import _gpu_engine
from tests.tensor_view_support import _assert_bits


def _assert_fp32_result(
    engine: ModelEngine[MaxGpuComputeBackend[DType.float32]],
    gpu: ModelBackwardResult,
    parameter_generation_id: String,
) raises:
    assert_equal(len(gpu.loss_bits), 1)
    assert_equal(len(gpu.input_gradient_bits), 4)
    assert_equal(gpu.parameter_generation_id, parameter_generation_id)
    var identity = max_gpu_device_identity(engine._backend)
    assert_equal(identity[0], "hip")
    assert_equal(identity[1].byte_length() > 0, True)
    assert_equal(gpu.compute_dtype, "fp32")


def _assert_matches_replica(
    primary: ModelBackwardResult,
    replica: ModelBackwardResult,
) raises:
    _assert_bits(primary.loss_bits, replica.loss_bits)
    _assert_bits(primary.input_gradient_bits, replica.input_gradient_bits)
    assert_equal(primary.gradient_count(), replica.gradient_count())
    for parameter_index in range(Int(primary.gradient_count())):
        assert_equal(
            primary.gradients[parameter_index].canonical_name,
            replica.gradients[parameter_index].canonical_name,
        )
        _assert_bits(
            primary.gradients[parameter_index].dimensions,
            replica.gradients[parameter_index].dimensions,
        )
        _assert_bits(
            primary.gradients[parameter_index].storage_bits,
            replica.gradients[parameter_index].storage_bits,
        )


def _assert_finite_storage(bits: List[UInt64], bfloat16: Bool) raises:
    var maximum = UInt64(UInt16.MAX) if bfloat16 else UInt64(UInt32.MAX)
    var shift = UInt32(16) if bfloat16 else UInt32(0)
    for word in bits:
        assert_equal(word <= maximum, True)
        var value = bitcast[DType.float32](UInt32(word) << shift)
        assert_equal(isfinite(value), True)


def _assert_current_gradient_storage(
    result: ModelBackwardResult,
    model: ModelConfiguration,
    batch_size: UInt64,
    bfloat16: Bool,
) raises:
    # Current graph inputs determine every role/shape; no snapshot count or band is copied.
    var plan: ParameterShapePlan
    try:
        plan = plan_parameter_shapes(model)
    except error:
        raise Error("unexpected_backward_plan_refusal:" + error.identifier())
    assert_equal(result.gradient_count(), UInt64(plan.descriptor_count()))
    assert_equal(
        result.compute_dtype,
        "bf16" if bfloat16 else "fp32",
    )
    assert_equal(
        UInt64(len(result.input_gradient_bits)),
        batch_size * UInt64(model.input_width()),
    )
    assert_equal(len(result.loss_bits), 1)
    _assert_finite_storage(result.input_gradient_bits, bfloat16)
    _assert_finite_storage(result.loss_bits, False)
    for index in range(plan.descriptor_count()):
        var descriptor: ParameterShapeDescriptor
        var shape: TensorShape
        try:
            descriptor = plan.descriptor_at(Int64(index))
            shape = descriptor.shape()
        except error:
            raise Error(
                "unexpected_backward_descriptor_refusal:" + error.identifier()
            )
        assert_equal(
            result.gradients[index].canonical_name, descriptor.canonical_name()
        )
        _assert_bits(result.gradients[index].dimensions, shape.dimensions())
        ref bits = result.gradients[index].storage_bits
        assert_equal(UInt64(len(bits)), shape.checked_element_count())
        _assert_finite_storage(bits, False)


def _mse_gpu_engine[
    dtype: DType
](model: ModelConfiguration) raises -> ModelEngine[MaxGpuComputeBackend[dtype]]:
    var source = _initialize(model, UInt64(0x123))
    var workload = _workload(2)
    return _gpu_engine[dtype](source, workload)


def _fused_gate_gradient_bits() raises -> List[UInt64]:
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("physical HIP device is unavailable")
    var up_host = context.enqueue_create_host_buffer[DType.bfloat16](1)
    var gate_host = context.enqueue_create_host_buffer[DType.bfloat16](1)
    var upstream_host = context.enqueue_create_host_buffer[DType.bfloat16](1)
    var gate_gradient_host = context.enqueue_create_host_buffer[DType.bfloat16](
        1
    )
    context.synchronize()
    _copy_bfloat16_bits_to_host_buffer([UInt16(0xC07C)], up_host)
    _copy_bfloat16_bits_to_host_buffer([UInt16(0xC080)], gate_host)
    _copy_bfloat16_bits_to_host_buffer([UInt16(0xC06C)], upstream_host)
    var up = context.enqueue_create_buffer[DType.bfloat16](1)
    var gate = context.enqueue_create_buffer[DType.bfloat16](1)
    var upstream = context.enqueue_create_buffer[DType.bfloat16](1)
    var up_gradient = context.enqueue_create_buffer[DType.bfloat16](1)
    var gate_gradient = context.enqueue_create_buffer[DType.bfloat16](1)
    context.enqueue_copy(dst_buf=up, src_buf=up_host)
    context.enqueue_copy(dst_buf=gate, src_buf=gate_host)
    context.enqueue_copy(dst_buf=upstream, src_buf=upstream_host)
    enqueue_max_gpu_swiglu_backward[DType.bfloat16](
        context,
        up,
        gate,
        upstream,
        up_gradient,
        gate_gradient,
        1,
        1,
    )
    context.enqueue_copy(dst_buf=gate_gradient_host, src_buf=gate_gradient)
    context.synchronize()
    return _bfloat16_result_storage_bits(gate_gradient_host, 1)


def _bfloat16_cross_entropy_gradient_bits() raises -> List[UInt64]:
    var context = open_max_gpu_device_context()
    if context.api() != "hip":
        raise Error("physical HIP device is unavailable")
    var probability_host = context.enqueue_create_host_buffer[DType.float32](2)
    var class_host = context.enqueue_create_host_buffer[DType.uint32](1)
    var gradient_host = context.enqueue_create_host_buffer[DType.bfloat16](2)
    context.synchronize()
    probability_host[0] = bitcast[DType.float32](UInt32(0x3F19999A))
    probability_host[1] = bitcast[DType.float32](UInt32(0x3ECCCCCD))
    class_host[0] = UInt32(0)
    var probability = context.enqueue_create_buffer[DType.float32](2)
    var class_index = context.enqueue_create_buffer[DType.uint32](1)
    var gradient = context.enqueue_create_buffer[DType.bfloat16](2)
    context.enqueue_copy(dst_buf=probability, src_buf=probability_host)
    context.enqueue_copy(dst_buf=class_index, src_buf=class_host)
    enqueue_max_gpu_cross_entropy_backward[DType.bfloat16](
        context,
        probability,
        class_index,
        gradient,
        1,
        2,
        1,
    )
    context.enqueue_copy(dst_buf=gradient_host, src_buf=gradient)
    context.synchronize()
    return _bfloat16_result_storage_bits(gradient_host, 2)
