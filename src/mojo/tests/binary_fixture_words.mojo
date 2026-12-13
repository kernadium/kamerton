"""Test-only little-endian fixture assembly, independent of production writers."""

from std.collections import List


def _write_little_endian_fixture_word(
    mut bytes: List[UInt8], offset: Int, value: UInt64, width: Int
):
    for index in range(width):
        bytes[offset + index] = UInt8(value >> UInt64(index * 8))
