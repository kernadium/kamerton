"""MAX runtime adapter for optimizer-owned AdamW32 device programs."""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import Pointer

from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
)
from kamerton_mojo.optimizer.device_program.max_gpu_adamw32 import (
    _AdamW32DeviceScalars,
    adamw32_parameter_device_kernel,
    advance_adamw32_products_device_kernel,
    advance_adamw32_update_count_device_kernel,
    fill_fp32_device_kernel,
    fill_uint64_device_kernel,
)


@fieldwise_init
struct _MaxGpuAdamWParameterLaunch(ImplicitlyCopyable):
    """Transient launch record built and consumed in `_enqueue_parameter_update`.

    Each `MutUntrackedOrigin` pointer borrows a live caller-owned `DeviceBuffer`
    for that single kernel enqueue and must never be retained past the call.
    """

    var parameter: Pointer[Float32, MutUntrackedOrigin]
    var gradient: Pointer[Float32, MutUntrackedOrigin]
    var next_first_products: Pointer[Float32, MutUntrackedOrigin]
    var next_second_products: Pointer[Float32, MutUntrackedOrigin]
    var next_parameter: Pointer[Float32, MutUntrackedOrigin]
    var next_first_moment: Pointer[Float32, MutUntrackedOrigin]
    var next_second_moment: Pointer[Float32, MutUntrackedOrigin]
    var active_cohorts: Pointer[UInt8, MutUntrackedOrigin]
    var element_count: Int32
    var scalars: _AdamW32DeviceScalars
    var status: Pointer[Int32, MutUntrackedOrigin]
    var nonfinite_failure_code: Int32
    var grid_dim: Int
    var block_dim: Int


def _build_adamw_parameter_launch_buffers(
    mut parameter: DeviceBuffer[DType.float32],
    mut gradient: DeviceBuffer[DType.float32],
    mut next_first_products: DeviceBuffer[DType.float32],
    mut next_second_products: DeviceBuffer[DType.float32],
    mut next_parameter: DeviceBuffer[DType.float32],
    mut next_first_moment: DeviceBuffer[DType.float32],
    mut next_second_moment: DeviceBuffer[DType.float32],
    mut active_cohorts: DeviceBuffer[DType.uint8],
    scalars: _AdamW32DeviceScalars,
    mut status: DeviceBuffer[DType.int32],
    nonfinite_failure_code: Int32,
    threads_per_block: Int,
) -> _MaxGpuAdamWParameterLaunch:
    return _MaxGpuAdamWParameterLaunch(
        parameter=parameter.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        gradient=gradient.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        next_first_products=(
            next_first_products.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        ),
        next_second_products=(
            next_second_products.unsafe_ptr().unsafe_origin_cast[
                MutUntrackedOrigin
            ]()
        ),
        next_parameter=next_parameter.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        next_first_moment=next_first_moment.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        next_second_moment=next_second_moment.unsafe_ptr().unsafe_origin_cast[
            MutUntrackedOrigin
        ](),
        active_cohorts=(
            active_cohorts.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        ),
        element_count=Int32(len(parameter)),
        scalars=scalars,
        status=status.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        nonfinite_failure_code=nonfinite_failure_code,
        grid_dim=_block_count(len(parameter), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_fill_fp32(
    context: DeviceContext,
    mut destination: DeviceBuffer[DType.float32],
    value: Float32,
    threads_per_block: Int,
) raises:
    context.enqueue_function[fill_fp32_device_kernel](
        destination.unsafe_ptr(),
        value,
        Int32(len(destination)),
        grid_dim=_block_count(len(destination), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_fill_uint64(
    context: DeviceContext,
    mut destination: DeviceBuffer[DType.uint64],
    value: UInt64,
    threads_per_block: Int,
) raises:
    context.enqueue_function[fill_uint64_device_kernel](
        destination.unsafe_ptr(),
        value,
        Int32(len(destination)),
        grid_dim=_block_count(len(destination), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_advance_adamw32_products(
    context: DeviceContext,
    mut first_products: DeviceBuffer[DType.float32],
    mut second_products: DeviceBuffer[DType.float32],
    mut next_first_products: DeviceBuffer[DType.float32],
    mut next_second_products: DeviceBuffer[DType.float32],
    mut active_cohorts: DeviceBuffer[DType.uint8],
    beta_one: Float32,
    beta_two: Float32,
    threads_per_block: Int,
) raises:
    context.enqueue_function[advance_adamw32_products_device_kernel](
        first_products.unsafe_ptr(),
        second_products.unsafe_ptr(),
        next_first_products.unsafe_ptr(),
        next_second_products.unsafe_ptr(),
        active_cohorts.unsafe_ptr(),
        beta_one,
        beta_two,
        Int32(len(first_products)),
        grid_dim=_block_count(len(first_products), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_advance_adamw32_update_count(
    context: DeviceContext,
    mut update_count: DeviceBuffer[DType.uint64],
    mut next_update_count: DeviceBuffer[DType.uint64],
    mut status: DeviceBuffer[DType.int32],
    overflow_status: Int32,
) raises:
    context.enqueue_function[advance_adamw32_update_count_device_kernel](
        update_count.unsafe_ptr(),
        next_update_count.unsafe_ptr(),
        status.unsafe_ptr(),
        overflow_status,
        # hardware: not_hardware derived: one update counter needs one thread.
        grid_dim=1,
        # hardware: not_hardware derived: one update counter needs one thread.
        block_dim=1,
    )


def enqueue_max_gpu_adamw32_parameter(
    context: DeviceContext,
    launch: _MaxGpuAdamWParameterLaunch,
    mut first_moment: DeviceBuffer[DType.float32],
    mut second_moment: DeviceBuffer[DType.float32],
) raises:
    context.enqueue_function[adamw32_parameter_device_kernel](
        launch.parameter,
        launch.gradient,
        first_moment.unsafe_ptr(),
        second_moment.unsafe_ptr(),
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
