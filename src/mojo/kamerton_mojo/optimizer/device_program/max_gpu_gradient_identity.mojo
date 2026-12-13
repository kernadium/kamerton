"""Raw resident-payload CRC completion using ordered parallel GF(2) chunks."""

from max.gpu import block_dim, block_idx, thread_idx
from kamerton_mojo.optimizer.device_program.pointers import (
    DeviceUInt8Pointer,
    DeviceUInt32Pointer,
)
from kamerton_mojo.tensorpack.crc32 import (
    _CRC32_CHUNK_BYTES,
    _crc32_shift_chunk,
    _crc32_shift_zeros,
    _crc32_table_byte,
)


@always_inline
def _write_crc_le(message: DeviceUInt8Pointer, crc_offset: Int, crc: UInt32):
    for index in range(4):
        message.unsafe_offset(crc_offset + index)[] = UInt8(
            crc >> UInt32(8 * index)
        )


@always_inline
def _crc_single_chunk(
    message: DeviceUInt8Pointer,
    payload_offset: Int,
    payload_bytes: Int,
    crc_offset: Int,
):
    if block_idx.x != 0 or thread_idx.x != 0:
        return
    var remainder = UInt32(0xFFFFFFFF)
    for index in range(payload_bytes):
        remainder = _crc32_table_byte(
            remainder, message.unsafe_offset(payload_offset + index)[]
        )
    _write_crc_le(message, crc_offset, remainder ^ UInt32(0xFFFFFFFF))


@always_inline
def _crc_chunks_step(
    message: DeviceUInt8Pointer,
    chunk_crcs: DeviceUInt32Pointer,
    payload_offset: Int,
    payload_bytes: Int,
    num_chunks: Int,
):
    var chunk_idx = Int(block_idx.x * block_dim.x + thread_idx.x)
    if chunk_idx >= num_chunks:
        return
    var start = chunk_idx * _CRC32_CHUNK_BYTES
    var stop = min(start + _CRC32_CHUNK_BYTES, payload_bytes)
    var remainder = UInt32(0xFFFFFFFF) if chunk_idx == 0 else UInt32(0)
    for index in range(start, stop):
        remainder = _crc32_table_byte(
            remainder, message.unsafe_offset(payload_offset + index)[]
        )
    chunk_crcs.unsafe_offset(chunk_idx)[] = remainder


@always_inline
def _crc_combine_step(
    message: DeviceUInt8Pointer,
    chunk_crcs: DeviceUInt32Pointer,
    payload_bytes: Int,
    num_chunks: Int,
    crc_offset: Int,
):
    if block_idx.x != 0 or thread_idx.x != 0:
        return
    if num_chunks <= 0:
        _write_crc_le(message, crc_offset, UInt32(0))
        return
    var acc = chunk_crcs.unsafe_offset(0)[]
    for idx in range(1, num_chunks - 1):
        acc = _crc32_shift_chunk(acc) ^ chunk_crcs.unsafe_offset(idx)[]
    if num_chunks > 1:
        var last_idx = num_chunks - 1
        var last_len = payload_bytes - last_idx * _CRC32_CHUNK_BYTES
        if last_len == _CRC32_CHUNK_BYTES:
            acc = _crc32_shift_chunk(acc) ^ chunk_crcs.unsafe_offset(last_idx)[]
        else:
            acc = (
                _crc32_shift_zeros(acc, last_len)
                ^ chunk_crcs.unsafe_offset(last_idx)[]
            )
    _write_crc_le(message, crc_offset, acc ^ UInt32(0xFFFFFFFF))


def gradient_payload_crc_device_kernel(
    message: DeviceUInt8Pointer,
    chunk_crcs: DeviceUInt32Pointer,
    payload_offset: Int32,
    payload_bytes: Int32,
    crc_offset: Int32,
    num_chunks: Int32,
    mode: Int32,
):
    """Mode 0: single chunk, Mode 1: parallel chunks, Mode 2: GF(2) combine."""
    if mode == 0:
        _crc_single_chunk(
            message, Int(payload_offset), Int(payload_bytes), Int(crc_offset)
        )
    elif mode == 1:
        _crc_chunks_step(
            message,
            chunk_crcs,
            Int(payload_offset),
            Int(payload_bytes),
            Int(num_chunks),
        )
    else:
        _crc_combine_step(
            message,
            chunk_crcs,
            Int(payload_bytes),
            Int(num_chunks),
            Int(crc_offset),
        )
