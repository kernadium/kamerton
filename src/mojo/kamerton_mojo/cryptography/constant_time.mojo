"""Equal-length byte and digest comparison without data-dependent branches.

Unequal lengths return False immediately, so input length is never hidden.
When lengths match, every byte pair is XOR-accumulated without an early exit.
"""

from std.collections import List


def _constant_time_equal[
    dtype: DType
](left: List[Scalar[dtype]], right: List[Scalar[dtype]]) -> Bool:
    """Compare equal-length unsigned integer lists without data-dependent exits."""
    if len(left) != len(right):
        return False
    var difference = Scalar[dtype](0)
    for index in range(len(left)):
        difference |= left[index] ^ right[index]
    return difference == 0


def _bytes_equal(left: List[UInt8], right: List[UInt8]) -> Bool:
    """Compare equal-length byte lists; unequal lengths return False immediately."""
    return _constant_time_equal[DType.uint8](left, right)


def _u32_equal(left: List[UInt32], right: List[UInt32]) -> Bool:
    """Compare equal-length 32-bit word lists; unequal lengths return False immediately."""
    return _constant_time_equal[DType.uint32](left, right)


def _hex_digit(value: UInt8) -> String:
    """Return the lowercase hexadecimal digit for a 4-bit nibble."""
    var digits = String("0123456789abcdef")
    var index = min(Int(value), 15)
    return String(digits[byte = index : index + 1])


def _u64_hex_identity(value: UInt64) -> String:
    """Format a 64-bit unsigned integer as lowercase 0x-prefixed 16-nibble hex."""
    var result = String("0x")
    for index in range(16):
        var shift = UInt64(60 - index * 4)
        result += _hex_digit(UInt8((value >> shift) & UInt64(0xF)))
    return result


def _append_u32_le(mut target: List[UInt8], bits: UInt32):
    """Append a 32-bit unsigned integer in little-endian byte order."""
    target.append(UInt8(bits))
    target.append(UInt8(bits >> UInt32(8)))
    target.append(UInt8(bits >> UInt32(16)))
    target.append(UInt8(bits >> UInt32(24)))


def _u32_list_le_bytes(values: List[UInt32]) -> List[UInt8]:
    """Encode a list of 32-bit unsigned integers as little-endian bytes."""
    var output = List[UInt8](capacity=len(values) * 4)
    for bits in values:
        _append_u32_le(output, bits)
    return output^


def _digest_matches(actual: String, expected: String) -> Bool:
    """Compare equal-length digest strings; unequal lengths return False at once."""
    var actual_bytes = actual.as_bytes()
    var expected_bytes = expected.as_bytes()
    if len(actual_bytes) != len(expected_bytes):
        return False
    var difference = UInt8(0)
    for index in range(len(actual_bytes)):
        difference |= actual_bytes[index] ^ expected_bytes[index]
    return difference == 0
