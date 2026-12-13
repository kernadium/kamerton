"""MAX host launches for ordered GRAPH-001 output and loss kernels."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
    _thread_count,
)
from kamerton_mojo.kernels.core.gpu_dispatch import (
    mean_row_loss_fp32_device_kernel,
    mean_squared_error_device_kernel,
    softmax_cross_entropy_rows_device_kernel,
    validate_class_indices_device_kernel,
)


comptime _SINGLE_REDUCTION_THREAD = 1


def enqueue_max_gpu_mean_squared_error[
    dtype: DType
](
    context: DeviceContext,
    mut prediction: DeviceBuffer[dtype],
    mut target: DeviceBuffer[dtype],
    mut loss: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    element_count: Int,
) raises:
    """Launch the ordered FP32 loss reduction over FP32 or BF16 operands."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[mean_squared_error_device_kernel[dtype]](
        prediction.unsafe_ptr(),
        target.unsafe_ptr(),
        loss.unsafe_ptr(),
        status.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_SINGLE_REDUCTION_THREAD,
        block_dim=_SINGLE_REDUCTION_THREAD,
    )


def enqueue_max_gpu_validate_class_indices(
    context: DeviceContext,
    mut class_index: DeviceBuffer[DType.uint32],
    mut status: DeviceBuffer[DType.int32],
    batch_size: Int,
    output_width: Int,
    failure_code: Int32,
) raises:
    if batch_size <= 0:
        return
    var threads_per_block = _thread_count()
    context.enqueue_function[validate_class_indices_device_kernel](
        class_index.unsafe_ptr(),
        status.unsafe_ptr(),
        Int32(batch_size),
        Int32(output_width),
        failure_code,
        grid_dim=_block_count(batch_size, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_softmax_cross_entropy_rows[
    dtype: DType
](
    context: DeviceContext,
    mut logits: DeviceBuffer[dtype],
    mut class_index: DeviceBuffer[DType.uint32],
    mut row_exponentials: DeviceBuffer[DType.float32],
    mut softmax_probability: DeviceBuffer[DType.float32],
    mut row_loss: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    batch_size: Int,
    output_width: Int,
    threads_per_block: Int,
) raises:
    """Launch one FP32 row softmax and loss over FP32 or BF16 logits."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[
        softmax_cross_entropy_rows_device_kernel[dtype, DType.float32]
    ](
        logits.unsafe_ptr(),
        class_index.unsafe_ptr(),
        row_exponentials.unsafe_ptr(),
        softmax_probability.unsafe_ptr(),
        row_loss.unsafe_ptr(),
        status.unsafe_ptr(),
        Int32(batch_size),
        Int32(output_width),
        grid_dim=_block_count(batch_size, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_mean_row_loss_fp32(
    context: DeviceContext,
    mut row_loss: DeviceBuffer[DType.float32],
    mut loss: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
    batch_size: Int,
) raises:
    context.enqueue_function[mean_row_loss_fp32_device_kernel](
        row_loss.unsafe_ptr(),
        loss.unsafe_ptr(),
        status.unsafe_ptr(),
        Int32(batch_size),
        grid_dim=_SINGLE_REDUCTION_THREAD,
        block_dim=_SINGLE_REDUCTION_THREAD,
    )
