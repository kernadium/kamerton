"""Bounded single-thread FIPS 180-4 SHA-256 for device-owned messages."""

from std.collections import Array
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast

from kamerton_mojo.cryptography.sha256 import (
    _INITIAL_STATE,
    _compress,
    _expand_schedule,
)
from kamerton_mojo.kernels.core.gpu_dispatch import (
    DeviceFloat32Pointer,
    DeviceUInt8Pointer,
)


def write_fp32_fingerprint_bytes_device_kernel(
    values: DeviceFloat32Pointer,
    message: DeviceUInt8Pointer,
    destination_offset: Int32,
    element_count: Int32,
):
    """Write exact little-endian fp32 storage bytes into registry framing."""

    var logical_index = Int(block_idx.x * block_dim.x + thread_idx.x)
    if logical_index >= Int(element_count):
        return
    var bits = bitcast[DType.uint32](values.unsafe_offset(logical_index)[])
    var offset = Int(destination_offset) + 4 * logical_index
    message.unsafe_offset(offset)[] = UInt8(bits)
    message.unsafe_offset(offset + 1)[] = UInt8(bits >> UInt32(8))
    message.unsafe_offset(offset + 2)[] = UInt8(bits >> UInt32(16))
    message.unsafe_offset(offset + 3)[] = UInt8(bits >> UInt32(24))


@always_inline
def _sha256_padded_byte(
    message: DeviceUInt8Pointer,
    message_length: Int,
    padded_length: Int,
    offset: Int,
) -> UInt8:
    if offset < message_length:
        return message.unsafe_offset(offset)[]
    if offset == message_length:
        return UInt8(0x80)
    if offset >= padded_length - 8:
        var byte_index = offset - (padded_length - 8)
        var bit_length = UInt64(message_length) * UInt64(8)
        return UInt8(bit_length >> UInt64(56 - 8 * byte_index))
    return UInt8(0)


@always_inline
def _sha256_message_schedule(
    mut schedule: Array[UInt32, 64],
    message: DeviceUInt8Pointer,
    length: Int,
    padded_length: Int,
    chunk_start: Int,
):
    for word_index in range(16):
        var offset = chunk_start + 4 * word_index
        schedule[word_index] = (
            (
                UInt32(
                    _sha256_padded_byte(message, length, padded_length, offset)
                )
                << UInt32(24)
            )
            | (
                UInt32(
                    _sha256_padded_byte(
                        message, length, padded_length, offset + 1
                    )
                )
                << UInt32(16)
            )
            | (
                UInt32(
                    _sha256_padded_byte(
                        message, length, padded_length, offset + 2
                    )
                )
                << UInt32(8)
            )
            | UInt32(
                _sha256_padded_byte(message, length, padded_length, offset + 3)
            )
        )
    _expand_schedule(schedule)


def sha256_bytes_device_kernel(
    message: DeviceUInt8Pointer,
    digest: DeviceUInt8Pointer,
    message_length: Int32,
):
    """Hash one exact message without materializing its bytes on the host."""

    if block_idx.x != 0 or thread_idx.x != 0:
        return
    var length = Int(message_length)
    var padded_length = ((length + 9 + 63) // 64) * 64
    var state: Array[UInt32, 8] = materialize[_INITIAL_STATE]()
    var schedule = Array[UInt32, 64](fill=UInt32(0))
    for chunk_start in range(0, padded_length, 64):
        _sha256_message_schedule(
            schedule, message, length, padded_length, chunk_start
        )
        _compress(state, schedule)
    for word_index in range(8):
        var word = state[word_index]
        digest.unsafe_offset(4 * word_index)[] = UInt8(word >> UInt32(24))
        digest.unsafe_offset(4 * word_index + 1)[] = UInt8(word >> UInt32(16))
        digest.unsafe_offset(4 * word_index + 2)[] = UInt8(word >> UInt32(8))
        digest.unsafe_offset(4 * word_index + 3)[] = UInt8(word)
