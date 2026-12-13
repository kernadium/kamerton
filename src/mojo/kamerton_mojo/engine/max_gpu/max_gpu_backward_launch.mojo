"""MAX host launches for ordered GRAPH-001 reverse, normalization, and projection kernels."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
    _enqueue_max_gpu_native_matrix,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
)
from kamerton_mojo.kernels.core.gpu_dispatch import (
    _add_gradients_device_kernel,
    copy_observation_fp32_device_kernel,
    _mean_squared_error_backward_device_kernel,
    _output_bias_gradient_device_kernel,
    _residual_backward_device_kernel,
    _rms_norm_input_gradient_device_kernel,
    _rms_norm_scale_gradient_device_kernel,
    softmax_cross_entropy_backward_device_kernel,
    _swiglu_backward_device_kernel,
)


def enqueue_max_gpu_mse_backward[
    dtype: DType
](
    context: DeviceContext,
    mut prediction: DeviceBuffer[dtype],
    mut target: DeviceBuffer[dtype],
    mut prediction_gradient: DeviceBuffer[dtype],
    element_count: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_mean_squared_error_backward_device_kernel[dtype]](
        prediction.unsafe_ptr(),
        target.unsafe_ptr(),
        prediction_gradient.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_cross_entropy_backward[
    dtype: DType
](
    context: DeviceContext,
    mut softmax_probability: DeviceBuffer[DType.float32],
    mut class_index: DeviceBuffer[DType.uint32],
    mut logits_gradient: DeviceBuffer[dtype],
    batch_size: Int,
    output_width: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    var element_count = batch_size * output_width
    context.enqueue_function[
        softmax_cross_entropy_backward_device_kernel[DType.float32, dtype]
    ](
        softmax_probability.unsafe_ptr(),
        class_index.unsafe_ptr(),
        logits_gradient.unsafe_ptr(),
        Int32(batch_size),
        Int32(output_width),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_residual_backward[
    dtype: DType
](
    context: DeviceContext,
    mut result_gradient: DeviceBuffer[dtype],
    mut residual_stream_gradient: DeviceBuffer[dtype],
    mut down_projection_gradient: DeviceBuffer[dtype],
    element_count: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_residual_backward_device_kernel[dtype]](
        result_gradient.unsafe_ptr(),
        residual_stream_gradient.unsafe_ptr(),
        down_projection_gradient.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_swiglu_backward[
    dtype: DType
](
    context: DeviceContext,
    mut up_projection: DeviceBuffer[dtype],
    mut gate_projection: DeviceBuffer[dtype],
    mut result_gradient: DeviceBuffer[dtype],
    mut up_projection_gradient: DeviceBuffer[dtype],
    mut gate_projection_gradient: DeviceBuffer[dtype],
    element_count: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_swiglu_backward_device_kernel[dtype]](
        up_projection.unsafe_ptr(),
        gate_projection.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        up_projection_gradient.unsafe_ptr(),
        gate_projection_gradient.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_add_gradients[
    dtype: DType
](
    context: DeviceContext,
    mut left_gradient: DeviceBuffer[dtype],
    mut right_gradient: DeviceBuffer[dtype],
    mut result_gradient: DeviceBuffer[dtype],
    element_count: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_add_gradients_device_kernel[dtype]](
        left_gradient.unsafe_ptr(),
        right_gradient.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_copy_observation_fp32(
    context: DeviceContext,
    mut source: DeviceBuffer[DType.float32],
    mut destination: DeviceBuffer[DType.float32],
    destination_offset: Int,
    element_count: Int,
    threads_per_block: Int,
) raises:
    context.enqueue_function[copy_observation_fp32_device_kernel](
        source.unsafe_ptr(),
        destination.unsafe_ptr(),
        Int32(destination_offset),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_rms_norm_backward[
    dtype: DType
](
    context: DeviceContext,
    mut residual_stream: DeviceBuffer[dtype],
    mut normalization_scale: DeviceBuffer[dtype],
    mut result_gradient: DeviceBuffer[dtype],
    mut inverse_root_mean_square: DeviceBuffer[DType.float32],
    mut input_gradient: DeviceBuffer[dtype],
    mut normalization_scale_gradient: DeviceBuffer[DType.float32],
    batch_size: Int,
    model_width: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_rms_norm_input_gradient_device_kernel[dtype]](
        residual_stream.unsafe_ptr(),
        normalization_scale.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        inverse_root_mean_square.unsafe_ptr(),
        input_gradient.unsafe_ptr(),
        Int32(batch_size),
        Int32(model_width),
        grid_dim=_block_count(batch_size, threads_per_block),
        block_dim=threads_per_block,
    )
    context.enqueue_function[_rms_norm_scale_gradient_device_kernel[dtype]](
        residual_stream.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        inverse_root_mean_square.unsafe_ptr(),
        normalization_scale_gradient.unsafe_ptr(),
        Int32(batch_size),
        Int32(model_width),
        grid_dim=_block_count(model_width, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_projection_input_gradient[
    dtype: DType
](
    context: DeviceContext,
    mut workspace: _MaxGpuMatrixWorkspace,
    mut result_gradient: DeviceBuffer[dtype],
    mut weight: DeviceBuffer[dtype],
    mut input_gradient: DeviceBuffer[dtype],
    batch_size: Int,
    input_width: Int,
    output_width: Int,
) raises:
    """Enqueue tiled `result_gradient @ weight` into the operand storage dtype."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    _enqueue_max_gpu_native_matrix[dtype, dtype, False](
        context,
        workspace,
        result_gradient.unsafe_ptr(),
        weight.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        input_gradient.unsafe_ptr(),
        batch_size,
        output_width,
        input_width,
    )


def enqueue_max_gpu_projection_weight_gradient[
    dtype: DType
](
    context: DeviceContext,
    mut workspace: _MaxGpuMatrixWorkspace,
    mut result_gradient: DeviceBuffer[dtype],
    mut input_values: DeviceBuffer[dtype],
    mut weight_gradient: DeviceBuffer[DType.float32],
    batch_size: Int,
    input_width: Int,
    output_width: Int,
) raises:
    """Enqueue tiled `result_gradient.T @ input` into fp32 storage."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    _enqueue_max_gpu_native_matrix[dtype, DType.float32, False](
        context,
        workspace,
        result_gradient.unsafe_ptr(),
        input_values.unsafe_ptr(),
        result_gradient.unsafe_ptr(),
        weight_gradient.unsafe_ptr(),
        output_width,
        batch_size,
        input_width,
        True,
    )


def enqueue_max_gpu_output_bias_gradient[
    dtype: DType
](
    context: DeviceContext,
    mut result_gradient: DeviceBuffer[dtype],
    mut bias_gradient: DeviceBuffer[DType.float32],
    batch_size: Int,
    output_width: Int,
    threads_per_block: Int,
) raises:
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[_output_bias_gradient_device_kernel[dtype]](
        result_gradient.unsafe_ptr(),
        bias_gradient.unsafe_ptr(),
        Int32(batch_size),
        Int32(output_width),
        grid_dim=_block_count(output_width, threads_per_block),
        block_dim=threads_per_block,
    )
