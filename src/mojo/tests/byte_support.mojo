"""Byte-list fixtures shared by the Mojo tests."""

from std.collections import List


def _bytes(value: String) -> List[UInt8]:
    var result = List[UInt8](capacity=value.byte_length())
    for byte in value.as_bytes():
        result.append(byte)
    return result^


def _u32_le_payload[dtype: DType](values: List[Scalar[dtype]]) -> List[UInt8]:
    var result = List[UInt8](capacity=len(values) * 4)
    for value in values:
        var bits = UInt32(value)
        result.append(UInt8(bits))
        result.append(UInt8(bits >> UInt32(8)))
        result.append(UInt8(bits >> UInt32(16)))
        result.append(UInt8(bits >> UInt32(24)))
    return result^
