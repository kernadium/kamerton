"""MAX host launch for the bounded device-side SHA-256 receipt."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import (
    _block_count,
)
from kamerton_mojo.kernels.core.gpu_sha256 import (
    sha256_bytes_device_kernel,
    write_fp32_fingerprint_bytes_device_kernel,
)


def enqueue_max_gpu_fingerprint_fp32_bytes(
    context: DeviceContext,
    mut values: DeviceBuffer[DType.float32],
    mut message: DeviceBuffer[DType.uint8],
    destination_offset: Int,
    threads_per_block: Int,
) raises:
    context.enqueue_function[write_fp32_fingerprint_bytes_device_kernel](
        values.unsafe_ptr(),
        message.unsafe_ptr(),
        Int32(destination_offset),
        Int32(len(values)),
        grid_dim=_block_count(len(values), threads_per_block),
        block_dim=threads_per_block,
    )


def enqueue_max_gpu_sha256(
    context: DeviceContext,
    mut message: DeviceBuffer[DType.uint8],
    mut digest: DeviceBuffer[DType.uint8],
) raises:
    context.enqueue_function[sha256_bytes_device_kernel](
        message.unsafe_ptr(),
        digest.unsafe_ptr(),
        Int32(len(message)),
        # hardware: not_hardware derived: SHA-256 of one bounded message is
        # sequential, so one thread is the whole problem.
        grid_dim=1,
        # hardware: not_hardware derived: one sequential hash; see grid_dim.
        block_dim=1,
    )
