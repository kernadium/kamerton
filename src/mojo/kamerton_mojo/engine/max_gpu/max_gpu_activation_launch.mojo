"""Reusable MAX host launches for ordered GRAPH-001 activation kernels."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
    _thread_count,
    enqueue_max_gpu_projection,
    enqueue_max_gpu_residual,
)
from kamerton_mojo.kernels.core.gpu_dispatch import (
    record_first_non_finite_device_kernel,
    rms_norm_forward_device_kernel,
    swiglu_forward_device_kernel,
)


def enqueue_max_gpu_rms_norm[
    dtype: DType
](
    context: DeviceContext,
    mut residual_stream: DeviceBuffer[dtype],
    mut normalization_scale: DeviceBuffer[dtype],
    mut normalized: DeviceBuffer[dtype],
    mut mean_square: DeviceBuffer[DType.float32],
    mut inverse_root_mean_square: DeviceBuffer[DType.float32],
    batch_size: Int,
    model_width: Int,
    rms_epsilon: Float32,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[rms_norm_forward_device_kernel[dtype]](
        residual_stream.unsafe_ptr(),
        normalization_scale.unsafe_ptr(),
        normalized.unsafe_ptr(),
        mean_square.unsafe_ptr(),
        inverse_root_mean_square.unsafe_ptr(),
        Int32(batch_size),
        Int32(model_width),
        rms_epsilon,
        grid_dim=_block_count(batch_size, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_swiglu[
    dtype: DType
](
    context: DeviceContext,
    mut up_projection: DeviceBuffer[dtype],
    mut gate_projection: DeviceBuffer[dtype],
    mut gated_activation: DeviceBuffer[dtype],
    element_count: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[swiglu_forward_device_kernel[dtype]](
        up_projection.unsafe_ptr(),
        gate_projection.unsafe_ptr(),
        gated_activation.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_finite_scan[
    dtype: DType
](
    context: DeviceContext,
    mut values: DeviceBuffer[dtype],
    element_count: Int,
    mut status: DeviceBuffer[DType.int32],
    failure_code: Int32,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    if element_count <= 0:
        return
    var threads_per_block = _thread_count()
    context.enqueue_function[record_first_non_finite_device_kernel[dtype]](
        values.unsafe_ptr(),
        Int32(element_count),
        status.unsafe_ptr(),
        failure_code,
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def _enqueue_swiglu_and_scan[
    compute_dtype: DType
](
    context: DeviceContext,
    mut up_projection: DeviceBuffer[compute_dtype],
    mut gate_projection: DeviceBuffer[compute_dtype],
    mut gated_activation: DeviceBuffer[compute_dtype],
    mut status: DeviceBuffer[DType.int32],
    intermediate_count: Int,
    threads: Int,
    failure_code: Int32,
) raises:
    enqueue_max_gpu_swiglu[compute_dtype](
        context,
        up_projection,
        gate_projection,
        gated_activation,
        intermediate_count,
        threads,
    )
    enqueue_max_gpu_finite_scan[compute_dtype](
        context, gated_activation, intermediate_count, status, failure_code
    )


def _enqueue_rms_norm_and_scans[
    compute_dtype: DType
](
    context: DeviceContext,
    mut residual: DeviceBuffer[compute_dtype],
    mut scale: DeviceBuffer[compute_dtype],
    mut normalized: DeviceBuffer[compute_dtype],
    mut mean_square: DeviceBuffer[DType.float32],
    mut inverse_root_mean_square: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    batch_size: Int,
    model_width: Int,
    rms_epsilon: Float32,
    threads: Int,
    failure_code: Int32,
) raises:
    enqueue_max_gpu_rms_norm[compute_dtype](
        context,
        residual,
        scale,
        normalized,
        mean_square,
        inverse_root_mean_square,
        batch_size,
        model_width,
        rms_epsilon,
        threads,
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, mean_square, batch_size, status, failure_code
    )
    enqueue_max_gpu_finite_scan[DType.float32](
        context, inverse_root_mean_square, batch_size, status, failure_code
    )
    enqueue_max_gpu_finite_scan[compute_dtype](
        context, normalized, batch_size * model_width, status, failure_code
    )


def _enqueue_projection_and_scan[
    compute_dtype: DType
](
    context: DeviceContext,
    mut matrix_workspace: _MaxGpuMatrixWorkspace,
    mut operand: DeviceBuffer[compute_dtype],
    mut weight: DeviceBuffer[compute_dtype],
    mut output: DeviceBuffer[compute_dtype],
    mut status: DeviceBuffer[DType.int32],
    batch_size: Int,
    left_width: Int,
    right_width: Int,
    failure_code: Int32,
) raises:
    enqueue_max_gpu_projection[compute_dtype](
        context,
        matrix_workspace,
        operand,
        weight,
        output,
        batch_size,
        left_width,
        right_width,
    )
    enqueue_max_gpu_finite_scan[compute_dtype](
        context, output, batch_size * right_width, status, failure_code
    )


def _enqueue_residual_and_scan[
    compute_dtype: DType
](
    context: DeviceContext,
    mut residual_in: DeviceBuffer[compute_dtype],
    mut down_projection: DeviceBuffer[compute_dtype],
    mut residual_out: DeviceBuffer[compute_dtype],
    mut status: DeviceBuffer[DType.int32],
    residual_count: Int,
    threads: Int,
    failure_code: Int32,
) raises:
    enqueue_max_gpu_residual[compute_dtype](
        context,
        residual_in,
        down_projection,
        residual_out,
        residual_count,
        threads,
    )
    enqueue_max_gpu_finite_scan[compute_dtype](
        context, residual_out, residual_count, status, failure_code
    )
