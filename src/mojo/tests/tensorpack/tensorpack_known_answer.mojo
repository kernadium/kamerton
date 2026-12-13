"""TENSORPACK-001 independent uint32 target[4] wire known answer.

The target is [29, 16, 62, 35]. Header/name and payload bytes are literal;
the fifty-byte alignment region is an explicit native zero fill. No producer
writer, CRC calculation or metadata generation supplies the expected bytes.
"""

from std.collections import Array, List

# Bytes0..77: complete file/record metadata, shape and the literal name "target".
comptime _KNOWN_ANSWER_HEADER: Array[UInt8, 78] = [
    0x6B,
    0x61,
    0x6D,
    0x65,
    0x72,
    0x74,
    0x6F,
    0x6E,
    0x5F,
    0x74,
    0x70,
    0x6B,
    0x00,
    0x00,
    0x00,
    0x00,
    0x01,
    0x00,
    0x00,
    0x00,
    0x01,
    0x00,
    0x00,
    0x00,
    0x40,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x06,
    0x00,
    0x07,
    0x01,
    0x00,
    0x00,
    0x00,
    0x00,
    0x04,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x10,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0xF1,
    0x9B,
    0x0E,
    0x2D,
    0x00,
    0x00,
    0x00,
    0x00,
    0x04,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x00,
    0x74,
    0x61,
    0x72,
    0x67,
    0x65,
    0x74,
]

# Bytes128..143: the four literal little-endian uint32 target values.
comptime _KNOWN_ANSWER_TARGET_PAYLOAD: Array[UInt8, 16] = [
    0x1D,
    0x00,
    0x00,
    0x00,
    0x10,
    0x00,
    0x00,
    0x00,
    0x3E,
    0x00,
    0x00,
    0x00,
    0x23,
    0x00,
    0x00,
    0x00,
]


def _append_literal_chunk[
    byte_count: Int
](mut bytes: List[UInt8], chunk: Array[UInt8, byte_count]):
    for byte in chunk:
        bytes.append(byte)


def _tensorpack_known_answer_bytes() -> List[UInt8]:
    var header: Array[UInt8, 78] = materialize[_KNOWN_ANSWER_HEADER]()
    # Bytes78..127 are solely alignment padding, not encoded fields.
    var padding = Array[UInt8, 50](fill=UInt8(0))
    var payload: Array[UInt8, 16] = materialize[_KNOWN_ANSWER_TARGET_PAYLOAD]()
    var bytes = List[UInt8](capacity=144)
    _append_literal_chunk[78](bytes, header)
    _append_literal_chunk[50](bytes, padding)
    _append_literal_chunk[16](bytes, payload)
    return bytes^
