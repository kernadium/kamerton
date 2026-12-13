"""MAX raw-buffer launch for ordered parallel chunked gradient CRC completion."""

from max.gpu.host import DeviceBuffer, DeviceContext

from kamerton_mojo.engine.max_gpu.max_gpu_resident_launch import _block_count
from kamerton_mojo.optimizer.device_program.max_gpu_gradient_identity import (
    _CRC32_CHUNK_BYTES,
    gradient_payload_crc_device_kernel,
)


def max_gpu_crc_chunk_count(payload_bytes: Int) -> Int:
    """Return number of _CRC32_CHUNK_BYTES chunks required for payload_bytes."""
    if payload_bytes <= 0:
        return 0
    return (payload_bytes + _CRC32_CHUNK_BYTES - 1) // _CRC32_CHUNK_BYTES


def enqueue_max_gpu_gradient_payload_crc(
    context: DeviceContext,
    mut message: DeviceBuffer[DType.uint8],
    payload_offset: Int,
    payload_bytes: Int,
    crc_offset: Int,
) raises:
    """Single-chunk CRC completion for bounded payloads."""
    var dummy_chunks = context.enqueue_create_buffer[DType.uint32](1)
    context.enqueue_function[gradient_payload_crc_device_kernel](
        message.unsafe_ptr(),
        dummy_chunks.unsafe_ptr(),
        Int32(payload_offset),
        Int32(payload_bytes),
        Int32(crc_offset),
        Int32(0),
        Int32(0),
        # hardware: not_hardware derived: single-chunk payload <= 4 KiB.
        grid_dim=1,
        # hardware: not_hardware derived: single-chunk payload; see grid_dim.
        block_dim=1,
    )
    _ = dummy_chunks^


def enqueue_max_gpu_gradient_payload_crc_chunked(
    context: DeviceContext,
    mut message: DeviceBuffer[DType.uint8],
    mut chunk_crcs: DeviceBuffer[DType.uint32],
    payload_offset: Int,
    payload_bytes: Int,
    crc_offset: Int,
    threads_per_block: Int,
) raises:
    """Compute per-chunk CRC-32s in parallel and combine in ascending order."""
    if payload_bytes <= _CRC32_CHUNK_BYTES:
        context.enqueue_function[gradient_payload_crc_device_kernel](
            message.unsafe_ptr(),
            chunk_crcs.unsafe_ptr(),
            Int32(payload_offset),
            Int32(payload_bytes),
            Int32(crc_offset),
            Int32(0),
            Int32(0),
            # hardware: not_hardware derived: single-chunk payload <= 4 KiB.
            grid_dim=1,
            # hardware: not_hardware derived: single-chunk payload; see grid_dim.
            block_dim=1,
        )
        return
    var num_chunks = max_gpu_crc_chunk_count(payload_bytes)
    if len(chunk_crcs) < num_chunks:
        raise Error("max_gpu_gradient_identity:chunk_scratch_too_small")
    context.enqueue_function[gradient_payload_crc_device_kernel](
        message.unsafe_ptr(),
        chunk_crcs.unsafe_ptr(),
        Int32(payload_offset),
        Int32(payload_bytes),
        Int32(crc_offset),
        Int32(num_chunks),
        Int32(1),
        grid_dim=_block_count(num_chunks, threads_per_block),
        block_dim=threads_per_block,
    )
    context.enqueue_function[gradient_payload_crc_device_kernel](
        message.unsafe_ptr(),
        chunk_crcs.unsafe_ptr(),
        Int32(payload_offset),
        Int32(payload_bytes),
        Int32(crc_offset),
        Int32(num_chunks),
        Int32(2),
        # hardware: not_hardware derived: ordered GF(2) combine over chunk CRCs.
        grid_dim=1,
        # hardware: not_hardware derived: ordered combine; see grid_dim.
        block_dim=1,
    )
