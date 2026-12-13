"""MAX runtime adapter for optimizer-owned hybrid-q8 device programs."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine._internal.max_gpu_adamw32_adapter import (
    _MaxGpuAdamWParameterLaunch,
)
from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
)
from kamerton_mojo.optimizer.device_program.max_gpu_q8_optimizer import (
    _Q8_BLOCK_SIZE,
    encode_q8_moment_device_kernel,
    fill_uint8_device_kernel,
    hybrid_q8_adamw_parameter_device_kernel,
    validate_q8_moment_device_kernel,
)


def enqueue_max_gpu_fill_uint8(
    context: DeviceContext,
    mut destination: DeviceBuffer[DType.uint8],
    value: UInt8,
    threads_per_block: Int,
) raises:
    context.enqueue_function[fill_uint8_device_kernel](
        destination.unsafe_ptr(),
        value,
        Int32(len(destination)),
        grid_dim=_block_count(len(destination), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_validate_q8_moment(
    context: DeviceContext,
    mut codes: DeviceBuffer[DType.uint8],
    mut scales: DeviceBuffer[DType.float32],
    second_moment: Bool,
    mut status: DeviceBuffer[DType.int32],
    failure_code: Int32,
) raises:
    context.enqueue_function[validate_q8_moment_device_kernel](
        codes.unsafe_ptr(),
        scales.unsafe_ptr(),
        Int32(len(codes)),
        Int32(len(scales)),
        Int32(1 if second_moment else 0),
        status.unsafe_ptr(),
        failure_code,
        grid_dim=max(1, len(scales)),
        block_dim=_Q8_BLOCK_SIZE,
    )


def enqueue_max_gpu_hybrid_q8_adamw_parameter(
    context: DeviceContext,
    launch: _MaxGpuAdamWParameterLaunch,
    mut first_codes: DeviceBuffer[DType.uint8],
    mut first_scales: DeviceBuffer[DType.float32],
    mut second_codes: DeviceBuffer[DType.uint8],
    mut second_scales: DeviceBuffer[DType.float32],
    mut signed_codebook: DeviceBuffer[DType.uint8],
    mut unsigned_codebook: DeviceBuffer[DType.uint8],
) raises:
    context.enqueue_function[hybrid_q8_adamw_parameter_device_kernel](
        launch.parameter,
        launch.gradient,
        first_codes.unsafe_ptr(),
        first_scales.unsafe_ptr(),
        second_codes.unsafe_ptr(),
        second_scales.unsafe_ptr(),
        signed_codebook.unsafe_ptr(),
        unsigned_codebook.unsafe_ptr(),
        launch.next_first_products,
        launch.next_second_products,
        launch.next_parameter,
        launch.next_first_moment,
        launch.next_second_moment,
        launch.active_cohorts,
        launch.element_count,
        launch.scalars,
        launch.status,
        launch.nonfinite_failure_code,
        grid_dim=launch.grid_dim,
        block_dim=launch.block_dim,
    )


def enqueue_max_gpu_encode_q8_moment(
    context: DeviceContext,
    mut logical_moment: DeviceBuffer[DType.float32],
    mut destination_codes: DeviceBuffer[DType.uint8],
    mut destination_scales: DeviceBuffer[DType.float32],
    mut codebook: DeviceBuffer[DType.uint8],
    second_moment: Bool,
    mut status: DeviceBuffer[DType.int32],
    failure_code: Int32,
) raises:
    context.enqueue_function[encode_q8_moment_device_kernel](
        logical_moment.unsafe_ptr(),
        destination_codes.unsafe_ptr(),
        destination_scales.unsafe_ptr(),
        codebook.unsafe_ptr(),
        Int32(len(logical_moment)),
        Int32(1 if second_moment else 0),
        status.unsafe_ptr(),
        failure_code,
        grid_dim=max(
            1, (len(logical_moment) + _Q8_BLOCK_SIZE - 1) // _Q8_BLOCK_SIZE
        ),
        block_dim=_Q8_BLOCK_SIZE,
    )
