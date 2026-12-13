"""MAX GPU loss, backward, and byte-transfer helpers for MaxGpuComputeBackend."""

from std.collections import List
from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine.device_backend import (
    BatchWidth,
    ProjectionShape,
    STATUS_CLASS_INDEX_OUT_OF_RANGE,
    STATUS_NON_FINITE,
)
from kamerton_mojo.engine.max_gpu.max_gpu_activation_launch import (
    enqueue_max_gpu_finite_scan,
)
from kamerton_mojo.engine.max_gpu.max_gpu_backward_launch import (
    enqueue_max_gpu_add_gradients,
    enqueue_max_gpu_cross_entropy_backward,
    enqueue_max_gpu_mse_backward,
    enqueue_max_gpu_output_bias_gradient,
    enqueue_max_gpu_projection_input_gradient,
    enqueue_max_gpu_projection_weight_gradient,
    enqueue_max_gpu_residual_backward,
    enqueue_max_gpu_rms_norm_backward,
    enqueue_max_gpu_swiglu_backward,
)
from kamerton_mojo.engine.max_gpu.max_gpu_forward_ops import _GpuBackendState
from kamerton_mojo.engine.max_gpu.max_gpu_loss_launch import (
    enqueue_max_gpu_mean_row_loss_fp32,
    enqueue_max_gpu_mean_squared_error,
    enqueue_max_gpu_softmax_cross_entropy_rows,
    enqueue_max_gpu_validate_class_indices,
)
from kamerton_mojo.engine.storage_bytes import (
    extract_storage_bits,
    pack_storage_bytes,
    unpack_storage_bytes,
    validate_storage_payload,
)


def gpu_upload_scalars[
    dtype: DType
](context: DeviceContext, values: List[Scalar[dtype]]) raises -> DeviceBuffer[
    dtype
]:
    var count = len(values)
    if count <= 0:
        raise Error("max_gpu_backend:empty_upload_extent")
    var host = context.enqueue_create_host_buffer[dtype](count)
    var device = context.enqueue_create_buffer[dtype](count)
    context.synchronize()
    for index in range(count):
        host[index] = values[index]
    context.enqueue_copy(dst_buf=device, src_buf=host)
    context.synchronize()
    _ = host^
    return device^


def gpu_upload_f32(
    context: DeviceContext, values: List[Float32]
) raises -> DeviceBuffer[DType.float32]:
    return gpu_upload_scalars[DType.float32](context, values)


def gpu_upload_u8(
    context: DeviceContext, values: List[UInt8]
) raises -> DeviceBuffer[DType.uint8]:
    return gpu_upload_scalars[DType.uint8](context, values)


def gpu_upload_bytes[
    dtype: DType
](
    context: DeviceContext, payload: List[UInt8], count: Int
) raises -> DeviceBuffer[dtype]:
    validate_storage_payload[dtype](payload, count)
    var host = context.enqueue_create_host_buffer[dtype](count)
    var device = context.enqueue_create_buffer[dtype](count)
    context.synchronize()
    unpack_storage_bytes[dtype](
        payload,
        count,
        host.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
    )
    context.enqueue_copy(dst_buf=device, src_buf=host)
    context.synchronize()
    _ = host^
    return device^


def gpu_download_bytes[
    dtype: DType
](context: DeviceContext, mut source: DeviceBuffer[dtype]) raises -> List[
    UInt8
]:
    var count = len(source)
    var host = context.enqueue_create_host_buffer[dtype](count)
    context.enqueue_copy(dst_buf=host, src_buf=source)
    context.synchronize()
    return pack_storage_bytes[dtype](
        host.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count
    )


def gpu_download_bits[
    dtype: DType
](context: DeviceContext, mut source: DeviceBuffer[dtype]) raises -> List[
    UInt64
]:
    var count = len(source)
    var host = context.enqueue_create_host_buffer[dtype](count)
    context.enqueue_copy(dst_buf=host, src_buf=source)
    context.synchronize()
    return extract_storage_bits[dtype](
        host.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), count
    )


def gpu_mse_loss_forward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut prediction: DeviceBuffer[dtype],
    mut target: DeviceBuffer[dtype],
    mut loss: DeviceBuffer[DType.float32],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_mean_squared_error[dtype](
        state.context, prediction, target, loss, status, count
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, loss, 1, status, STATUS_NON_FINITE
    )


def gpu_cross_entropy_loss_forward[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    mut logits: DeviceBuffer[dtype],
    mut classes: DeviceBuffer[DType.uint32],
    mut softmax_prob: DeviceBuffer[DType.float32],
    mut loss: DeviceBuffer[DType.float32],
    dims: BatchWidth,
    mut status: DeviceBuffer[DType.int32],
) raises:
    var count = dims.count()
    enqueue_max_gpu_validate_class_indices(
        state.context,
        classes,
        status,
        dims.batch,
        dims.width,
        STATUS_CLASS_INDEX_OUT_OF_RANGE,
    )
    enqueue_max_gpu_softmax_cross_entropy_rows[dtype](
        state.context,
        logits,
        classes,
        state.ce_exponentials,
        softmax_prob,
        state.ce_row_loss,
        status,
        dims.batch,
        dims.width,
        state.threads,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, state.ce_exponentials, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, softmax_prob, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, state.ce_row_loss, dims.batch, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_mean_row_loss_fp32(
        state.context, state.ce_row_loss, loss, status, dims.batch
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, loss, 1, status, STATUS_NON_FINITE
    )


def gpu_mse_loss_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut prediction: DeviceBuffer[dtype],
    mut target: DeviceBuffer[dtype],
    mut pred_grad: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_mse_backward[dtype](
        state.context, prediction, target, pred_grad, count, state.threads
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, pred_grad, count, status, STATUS_NON_FINITE
    )


def gpu_cross_entropy_loss_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut softmax_prob: DeviceBuffer[DType.float32],
    mut classes: DeviceBuffer[DType.uint32],
    mut logits_grad: DeviceBuffer[dtype],
    dims: BatchWidth,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_cross_entropy_backward[dtype](
        state.context,
        softmax_prob,
        classes,
        logits_grad,
        dims.batch,
        dims.width,
        state.threads,
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, logits_grad, dims.count(), status, STATUS_NON_FINITE
    )


def gpu_project_backward[
    dtype: DType
](
    mut state: _GpuBackendState[dtype],
    mut input: DeviceBuffer[dtype],
    mut weight: DeviceBuffer[dtype],
    mut out_grad: DeviceBuffer[dtype],
    mut input_grad: DeviceBuffer[dtype],
    mut weight_grad: DeviceBuffer[DType.float32],
    shape: ProjectionShape,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_projection_input_gradient[dtype](
        state.context,
        state.workspace,
        out_grad,
        weight,
        input_grad,
        shape.batch,
        shape.input_width,
        shape.output_width,
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context,
        input_grad,
        shape.batch * shape.input_width,
        status,
        STATUS_NON_FINITE,
    )
    enqueue_max_gpu_projection_weight_gradient[dtype](
        state.context,
        state.workspace,
        out_grad,
        input,
        weight_grad,
        shape.batch,
        shape.input_width,
        shape.output_width,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context,
        weight_grad,
        shape.output_width * shape.input_width,
        status,
        STATUS_NON_FINITE,
    )


def gpu_output_bias_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut out_grad: DeviceBuffer[dtype],
    mut bias_grad: DeviceBuffer[DType.float32],
    dims: BatchWidth,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_output_bias_gradient[dtype](
        state.context,
        out_grad,
        bias_grad,
        dims.batch,
        dims.width,
        state.threads,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, bias_grad, dims.width, status, STATUS_NON_FINITE
    )


def gpu_rms_norm_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut residual: DeviceBuffer[dtype],
    mut scale: DeviceBuffer[dtype],
    mut out_grad: DeviceBuffer[dtype],
    mut inv_rms: DeviceBuffer[DType.float32],
    mut input_grad: DeviceBuffer[dtype],
    mut scale_grad: DeviceBuffer[DType.float32],
    dims: BatchWidth,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_rms_norm_backward[dtype](
        state.context,
        residual,
        scale,
        out_grad,
        inv_rms,
        input_grad,
        scale_grad,
        dims.batch,
        dims.width,
        state.threads,
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, input_grad, dims.count(), status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        state.context, scale_grad, dims.width, status, STATUS_NON_FINITE
    )


def gpu_swiglu_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut up: DeviceBuffer[dtype],
    mut gate: DeviceBuffer[dtype],
    mut out_grad: DeviceBuffer[dtype],
    mut up_grad: DeviceBuffer[dtype],
    mut gate_grad: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_swiglu_backward[dtype](
        state.context,
        up,
        gate,
        out_grad,
        up_grad,
        gate_grad,
        count,
        state.threads,
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, up_grad, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, gate_grad, count, status, STATUS_NON_FINITE
    )


def gpu_residual_backward[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut out_grad: DeviceBuffer[dtype],
    mut bypass_grad: DeviceBuffer[dtype],
    mut down_grad: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_residual_backward[dtype](
        state.context, out_grad, bypass_grad, down_grad, count, state.threads
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, bypass_grad, count, status, STATUS_NON_FINITE
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, down_grad, count, status, STATUS_NON_FINITE
    )


def gpu_add_gradients[
    dtype: DType
](
    state: _GpuBackendState[dtype],
    mut left: DeviceBuffer[dtype],
    mut right: DeviceBuffer[dtype],
    mut result: DeviceBuffer[dtype],
    count: Int,
    mut status: DeviceBuffer[DType.int32],
) raises:
    enqueue_max_gpu_add_gradients[dtype](
        state.context, left, right, result, count, state.threads
    )
    enqueue_max_gpu_finite_scan[dtype](
        state.context, result, count, status, STATUS_NON_FINITE
    )
