"""Bounded byte cursor helpers for the two closed optimizer-state grammars."""

from std.collections import List

from kamerton_mojo.cryptography import _is_lowercase_sha256
from kamerton_mojo.optimizer.errors import OptimizerStateError


def _expect(
    bytes: List[UInt8],
    mut offset: Int,
    expected: String,
    refusal: OptimizerStateError,
) raises OptimizerStateError:
    var expected_bytes = expected.as_bytes()
    if offset < 0 or len(expected_bytes) > len(bytes) - offset:
        raise refusal
    for index in range(len(expected_bytes)):
        if bytes[offset + index] != expected_bytes[index]:
            raise refusal
    offset += len(expected_bytes)


def _next_is(bytes: List[UInt8], offset: Int, expected: UInt8) -> Bool:
    return offset >= 0 and offset < len(bytes) and bytes[offset] == expected


def _read_ascii_string(
    bytes: List[UInt8], mut offset: Int, refusal: OptimizerStateError
) raises OptimizerStateError -> String:
    _expect(bytes, offset, '"', refusal)
    var value = List[UInt8]()
    while offset < len(bytes):
        var byte = bytes[offset]
        if byte == UInt8(ord('"')):
            offset += 1
            try:
                return String(from_utf8=value)
            except _:
                raise refusal
        if byte < 0x20 or byte > 0x7E or byte == UInt8(ord("\\")):
            raise refusal
        value.append(byte)
        offset += 1
    raise refusal


def _read_sha256(
    bytes: List[UInt8], mut offset: Int, refusal: OptimizerStateError
) raises OptimizerStateError -> String:
    var value = _read_ascii_string(bytes, offset, refusal)
    if not _is_lowercase_sha256(value):
        raise refusal
    return value


def _read_decimal(
    bytes: List[UInt8],
    mut offset: Int,
    maximum: UInt64,
    refusal: OptimizerStateError,
) raises OptimizerStateError -> UInt64:
    if offset >= len(bytes) or bytes[offset] < 48 or bytes[offset] > 57:
        raise refusal
    if (
        bytes[offset] == 48
        and offset + 1 < len(bytes)
        and bytes[offset + 1] >= 48
        and bytes[offset + 1] <= 57
    ):
        raise refusal
    var value = UInt64(0)
    while offset < len(bytes) and bytes[offset] >= 48 and bytes[offset] <= 57:
        var digit = UInt64(bytes[offset] - 48)
        if digit > maximum or value > (maximum - digit) // UInt64(10):
            raise refusal
        value = value * UInt64(10) + digit
        offset += 1
    return value


def _read_quoted_u64(
    bytes: List[UInt8],
    mut offset: Int,
    maximum: UInt64,
    positive: Bool,
    refusal: OptimizerStateError,
) raises OptimizerStateError -> UInt64:
    _expect(bytes, offset, '"', refusal)
    var value = _read_decimal(bytes, offset, maximum, refusal)
    _expect(bytes, offset, '"', refusal)
    if positive and value == 0:
        raise refusal
    return value


def _finish(
    bytes: List[UInt8], offset: Int, refusal: OptimizerStateError
) raises OptimizerStateError:
    if offset != len(bytes):
        raise refusal
