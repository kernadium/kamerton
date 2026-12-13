"""Canonical projection, residual and round-in launches for resident graphs."""

from max.gpu.host import DeviceBuffer, DeviceContext
from kamerton_mojo.engine.max_gpu.max_gpu_resident_result import (
    MaxGpuExecutionError,
)
from kamerton_mojo.engine._internal.native_gpu_matrix_storage import (
    _MaxGpuMatrixWorkspace,
    _enqueue_max_gpu_native_matrix,
)
from kamerton_mojo.kernels.core.gpu_dispatch import (
    residual_forward_device_kernel,
    round_fp32_to_bf16_device_kernel,
)


def _threads_per_block() raises MaxGpuExecutionError -> Int:
    # compile_target: the MAX shipping/typecheck and three GPU test recipes pass
    # MOJO_MAX_TARGET_FLAGS explicitly. The selected compiler attributes supply
    # warp width; changing that target changes launch geometry and requires fresh
    # source/recipe/image-bound qualification. No autodetected host fact is used.
    var threads_per_block = Int(DeviceContext.default_device_info.warp_size)
    if threads_per_block <= 0:
        raise MaxGpuExecutionError.invalid_launch_geometry
    return threads_per_block


def _thread_count() raises -> Int:
    try:
        return _threads_per_block()
    except error:
        raise Error("max_gpu_graph:" + error.identifier())


def _block_count(element_count: Int, threads_per_block: Int) -> Int:
    return (element_count + threads_per_block - 1) // threads_per_block


def enqueue_max_gpu_projection[
    storage_dtype: DType
](
    context: DeviceContext,
    mut workspace: _MaxGpuMatrixWorkspace,
    mut input_device: DeviceBuffer[storage_dtype],
    mut weight_device: DeviceBuffer[storage_dtype],
    mut output_device: DeviceBuffer[storage_dtype],
    output_rows: Int,
    shared_dimension: Int,
    output_columns: Int,
) raises:
    """Named native storage/launch adapter for the common numerical projection."""
    comptime if storage_dtype != DType.float32 and storage_dtype != DType.bfloat16:
        raise Error("max_gpu_projection_compute_dtype_not_admitted")
    _enqueue_max_gpu_native_matrix[storage_dtype, storage_dtype, True](
        context,
        workspace,
        input_device.unsafe_ptr(),
        weight_device.unsafe_ptr(),
        input_device.unsafe_ptr(),
        output_device.unsafe_ptr(),
        output_rows,
        shared_dimension,
        output_columns,
    )


def enqueue_max_gpu_biased_projection[
    dtype: DType
](
    context: DeviceContext,
    mut workspace: _MaxGpuMatrixWorkspace,
    mut input_device: DeviceBuffer[dtype],
    mut weight_device: DeviceBuffer[dtype],
    mut bias_device: DeviceBuffer[dtype],
    mut output_device: DeviceBuffer[dtype],
    output_rows: Int,
    shared_dimension: Int,
    output_columns: Int,
) raises:
    """Enqueue one projection-plus-bias output store in the storage dtype."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    _enqueue_max_gpu_native_matrix[dtype, dtype, True, True](
        context,
        workspace,
        input_device.unsafe_ptr(),
        weight_device.unsafe_ptr(),
        bias_device.unsafe_ptr(),
        output_device.unsafe_ptr(),
        output_rows,
        shared_dimension,
        output_columns,
    )


def enqueue_max_gpu_residual[
    dtype: DType
](
    context: DeviceContext,
    mut residual_device: DeviceBuffer[dtype],
    mut projection_device: DeviceBuffer[dtype],
    mut result_device: DeviceBuffer[dtype],
    result_element_count: Int,
    threads_per_block: Int,
) raises:
    """Enqueue the residual kernel: fp32 add, stored in the storage dtype."""
    comptime assert dtype == DType.float32 or dtype == DType.bfloat16
    context.enqueue_function[residual_forward_device_kernel[dtype]](
        residual_device.unsafe_ptr(),
        projection_device.unsafe_ptr(),
        result_device.unsafe_ptr(),
        Int32(result_element_count),
        grid_dim=_block_count(result_element_count, threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_round_fp32_to_bf16(
    context: DeviceContext,
    mut source_device: DeviceBuffer[DType.float32],
    mut destination_device: DeviceBuffer[DType.bfloat16],
    element_count: Int,
    threads_per_block: Int,
) raises:
    """Enqueue one exact compute-parameter round-in on the device."""

    context.enqueue_function[round_fp32_to_bf16_device_kernel](
        source_device.unsafe_ptr(),
        destination_device.unsafe_ptr(),
        Int32(element_count),
        grid_dim=_block_count(element_count, threads_per_block),
        block_dim=threads_per_block,
    )
