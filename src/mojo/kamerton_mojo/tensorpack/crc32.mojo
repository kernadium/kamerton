"""Shared backend-free TensorPack payload CRC32 transition and GF(2) combine."""

from std.builtin.globals import global_constant
from std.collections import Array
from std.memory import Pointer

comptime _CRC32_POLY = UInt32(0xEDB88320)
comptime _CRC32_CHUNK_BYTES = 4096

comptime _CRC32_NIBBLE_TABLE: Array[UInt32, 16] = [
    0x00000000,
    0x1DB71064,
    0x3B6E20C8,
    0x26D930AC,
    0x76DC4190,
    0x6B6B51F4,
    0x4DB26158,
    0x5005713C,
    0xEDB88320,
    0xF00F9344,
    0xD6D6A3E8,
    0xCB61B38C,
    0x9B64C2B0,
    0x86D3D2D4,
    0xA00AE278,
    0xBDBDF21C,
]


@always_inline
def _crc32_byte(remainder: UInt32, value: UInt8) -> UInt32:
    var next_remainder = remainder ^ UInt32(value)
    for _ in range(8):
        var low_bit = next_remainder & UInt32(1)
        next_remainder = (next_remainder >> UInt32(1)) ^ (
            _CRC32_POLY if low_bit != 0 else UInt32(0)
        )
    return next_remainder


@always_inline
def _crc32_host_byte(remainder: UInt32, value: UInt8) -> UInt32:
    var next_remainder = remainder ^ UInt32(value)
    next_remainder = (next_remainder >> UInt32(4)) ^ global_constant[
        _CRC32_NIBBLE_TABLE
    ]()[Int(next_remainder & UInt32(0x0F))]
    return (next_remainder >> UInt32(4)) ^ global_constant[
        _CRC32_NIBBLE_TABLE
    ]()[Int(next_remainder & UInt32(0x0F))]


def _build_crc32_byte_table() -> Array[UInt32, 256]:
    var table = Array[UInt32, 256](fill=UInt32(0))
    for entry in range(256):
        table[entry] = _crc32_byte(UInt32(0), UInt8(entry))
    return table^


def _build_crc32_slice8_tables() -> Array[UInt32, 2048]:
    var tables = Array[UInt32, 2048](fill=UInt32(0))
    for entry in range(256):
        tables[entry] = _crc32_byte(UInt32(0), UInt8(entry))
    for stride in range(1, 8):
        var prev_base = (stride - 1) * 256
        var cur_base = stride * 256
        for entry in range(256):
            var prev = tables[prev_base + entry]
            tables[cur_base + entry] = (prev >> UInt32(8)) ^ tables[
                Int(prev & UInt32(0xFF))
            ]
    return tables^


comptime _CRC32_BYTE_TABLE: Array[UInt32, 256] = _build_crc32_byte_table()
comptime _CRC32_SLICE8_TABLES: Array[
    UInt32, 2048
] = _build_crc32_slice8_tables()


@always_inline
def _crc32_table_byte(remainder: UInt32, value: UInt8) -> UInt32:
    var index = Int((remainder ^ UInt32(value)) & UInt32(0xFF))
    return (remainder >> UInt32(8)) ^ global_constant[_CRC32_BYTE_TABLE]()[
        index
    ]


def _crc32_host_raw_slice8(
    data_ptr: Pointer[UInt8, ImmutAnyOrigin],
    byte_count: Int,
    init_remainder: UInt32,
) -> UInt32:
    """Compute raw reflected IEEE CRC-32 remainder over byte_count bytes."""
    ref tables = global_constant[_CRC32_SLICE8_TABLES]()
    var rem = init_remainder
    var pos = 0
    var fast_end = byte_count - (byte_count % 8)
    while pos < fast_end:
        var chunk_ptr = data_ptr.unsafe_offset(pos)
        var w0 = (
            UInt32(chunk_ptr.unsafe_offset(0)[])
            | (UInt32(chunk_ptr.unsafe_offset(1)[]) << UInt32(8))
            | (UInt32(chunk_ptr.unsafe_offset(2)[]) << UInt32(16))
            | (UInt32(chunk_ptr.unsafe_offset(3)[]) << UInt32(24))
        )
        var one = rem ^ w0
        rem = (
            tables[7 * 256 + Int(one & UInt32(0xFF))]
            ^ tables[6 * 256 + Int((one >> UInt32(8)) & UInt32(0xFF))]
            ^ tables[5 * 256 + Int((one >> UInt32(16)) & UInt32(0xFF))]
            ^ tables[4 * 256 + Int(one >> UInt32(24))]
            ^ tables[3 * 256 + Int(chunk_ptr.unsafe_offset(4)[])]
            ^ tables[2 * 256 + Int(chunk_ptr.unsafe_offset(5)[])]
            ^ tables[1 * 256 + Int(chunk_ptr.unsafe_offset(6)[])]
            ^ tables[Int(chunk_ptr.unsafe_offset(7)[])]
        )
        pos += 8
    while pos < byte_count:
        var idx = Int(
            (rem ^ UInt32(data_ptr.unsafe_offset(pos)[])) & UInt32(0xFF)
        )
        rem = (rem >> UInt32(8)) ^ tables[idx]
        pos += 1
    return rem


@always_inline
def _gf2_matrix_times(mat: Array[UInt32, 32], vec: UInt32) -> UInt32:
    var total = UInt32(0)
    var bits = vec
    var row = 0
    while bits != UInt32(0):
        if (bits & UInt32(1)) != UInt32(0):
            total ^= mat[row]
        bits >>= UInt32(1)
        row += 1
    return total


@always_inline
def _gf2_matrix_square(mat: Array[UInt32, 32]) -> Array[UInt32, 32]:
    var squared = Array[UInt32, 32](fill=UInt32(0))
    for row in range(32):
        squared[row] = _gf2_matrix_times(mat, mat[row])
    return squared^


def _gf2_zero_byte_matrix() -> Array[UInt32, 32]:
    """Return the GF(2) 32x32 operator for shifting CRC-32 by one zero byte."""
    var mat = Array[UInt32, 32](fill=UInt32(0))
    mat[0] = _CRC32_POLY
    var bit = UInt32(1)
    for row in range(1, 32):
        mat[row] = bit
        bit <<= UInt32(1)
    mat = _gf2_matrix_square(mat)
    mat = _gf2_matrix_square(mat)
    return _gf2_matrix_square(mat)


def _gf2_matrix_pow_bytes(byte_count: Int) -> Array[UInt32, 32]:
    """Return the GF(2) operator for shifting CRC-32 by byte_count zero bytes."""
    var result = Array[UInt32, 32](fill=UInt32(0))
    for row in range(32):
        result[row] = UInt32(1) << UInt32(row)
    var base = _gf2_zero_byte_matrix()
    var remaining = byte_count
    while remaining > 0:
        if (remaining & 1) != 0:
            var next_res = Array[UInt32, 32](fill=UInt32(0))
            for row in range(32):
                next_res[row] = _gf2_matrix_times(base, result[row])
            result = next_res^
        remaining >>= 1
        if remaining > 0:
            base = _gf2_matrix_square(base)
    return result^


comptime _CRC32_ZERO_BYTE_MATRIX: Array[UInt32, 32] = _gf2_zero_byte_matrix()
comptime _CRC32_CHUNK_MATRIX: Array[UInt32, 32] = _gf2_matrix_pow_bytes(
    _CRC32_CHUNK_BYTES
)


@always_inline
def _crc32_shift_zeros(remainder: UInt32, byte_count: Int) -> UInt32:
    """Advance raw reflected CRC-32 remainder across byte_count zero bytes."""
    if byte_count <= 0:
        return remainder
    var cur = remainder
    var mat: Array[UInt32, 32] = materialize[_CRC32_ZERO_BYTE_MATRIX]()
    var remaining = byte_count
    while remaining > 0:
        if (remaining & 1) != 0:
            cur = _gf2_matrix_times(mat, cur)
        remaining >>= 1
        if remaining > 0:
            mat = _gf2_matrix_square(mat)
    return cur


@always_inline
def _crc32_shift_chunk(remainder: UInt32) -> UInt32:
    """Advance raw reflected CRC-32 remainder by exactly _CRC32_CHUNK_BYTES."""
    return _gf2_matrix_times(global_constant[_CRC32_CHUNK_MATRIX](), remainder)
