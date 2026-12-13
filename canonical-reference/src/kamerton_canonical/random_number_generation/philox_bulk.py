"""Bulk standard-library PRNG-001 Philox4x32-10 centered-unit float32 stream generator."""

from __future__ import annotations

import array
import sys
from typing import Final

from .errors import RandomInputError
from .philox import (
    _KEY_INCREMENT_ONE,
    _KEY_INCREMENT_ZERO,
    _MULTIPLIER_ONE,
    _MULTIPLIER_ZERO,
    _ROUND_COUNT,
    _WORD_MASK,
)
from .stream import RandomStream

_PHILOX_LANES: Final = 4
_HALF_PRECISION_UNIT: Final = 1 << 23
_CENTERED_SCALE: Final = 1.0 / float(_HALF_PRECISION_UNIT)
_MAXIMUM_WORD_COUNT: Final = (1 << 66) - 1


def _round_key_pairs(seed: int) -> tuple[tuple[int, int, int, int], ...]:
    key_zero = seed & _WORD_MASK
    key_one = (seed >> 32) & _WORD_MASK
    keys: list[tuple[int, int]] = []
    for round_number in range(_ROUND_COUNT):
        keys.append((key_zero, key_one))
        if round_number + 1 < _ROUND_COUNT:
            key_zero = (key_zero + _KEY_INCREMENT_ZERO) & _WORD_MASK
            key_one = (key_one + _KEY_INCREMENT_ONE) & _WORD_MASK
    return tuple(
        (keys[idx][0], keys[idx][1], keys[idx + 1][0], keys[idx + 1][1])
        for idx in range(0, _ROUND_COUNT, 2)
    )


def generate_centered_unit_f32_bytes(stream: RandomStream, count: int) -> bytes:
    """Generate count little-endian binary32 values in [-1, 1) bit-exact with PRNG-001.

    Uses only the Python standard library so random_number_generation stays ARCH-001 compliant
    while computing all four Philox4x32-10 lanes once per block. For every 24-bit top word
    t = word >> 8, (t - 2^23) * 2^-23 is exact in IEEE-754 binary32 and matches
    float32(float32(2.0) * float32(uniform_fraction(word)) - float32(1.0)) bit for bit.
    """
    if type(stream) is not RandomStream:
        raise RandomInputError("stream must be a registered RandomStream")
    if type(count) is not int or count < 0 or count > _MAXIMUM_WORD_COUNT:
        raise RandomInputError("count must be a non-negative integer within the PRNG-001 range")
    if count == 0:
        return b""
    m0 = _MULTIPLIER_ZERO
    m1 = _MULTIPLIER_ONE
    mask = _WORD_MASK
    s_lo = stream.stream_id & mask
    s_hi = (stream.stream_id >> 32) & mask
    key_pairs = _round_key_pairs(stream.seed)
    half = _HALF_PRECISION_UNIT
    scale = _CENTERED_SCALE
    blocks = (count + _PHILOX_LANES - 1) // _PHILOX_LANES
    out = array.array("f", [0.0]) * (blocks * _PHILOX_LANES)
    idx = 0
    for block in range(blocks):
        c0 = block & mask
        c1 = block >> 32
        c2 = s_lo
        c3 = s_hi
        for ka0, ka1, kb0, kb1 in key_pairs:
            p0 = m0 * c0
            p1 = m1 * c2
            c0 = ((p1 >> 32) ^ c1 ^ ka0) & mask
            c1 = p1 & mask
            c2 = ((p0 >> 32) ^ c3 ^ ka1) & mask
            c3 = p0 & mask
            p0 = m0 * c0
            p1 = m1 * c2
            c0 = ((p1 >> 32) ^ c1 ^ kb0) & mask
            c1 = p1 & mask
            c2 = ((p0 >> 32) ^ c3 ^ kb1) & mask
            c3 = p0 & mask
        out[idx] = ((c0 >> 8) - half) * scale
        out[idx + 1] = ((c1 >> 8) - half) * scale
        out[idx + 2] = ((c2 >> 8) - half) * scale
        out[idx + 3] = ((c3 >> 8) - half) * scale
        idx += 4
    result = out[:count]
    if sys.byteorder != "little":
        result.byteswap()
    return result.tobytes()
