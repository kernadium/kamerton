"""Exact PRNG-001 full24 closed-open binary32 conversion."""

import struct
from typing import Final, cast

from .errors import _require_unsigned

_WORD_MASK: Final = 0xFFFF_FFFF


def _round_binary32(value: float) -> float:
    return cast(float, struct.unpack("<f", struct.pack("<f", value))[0])


def binary32_bits(value: float) -> int:
    """Return the binary32 bit pattern of a representable value or refuse overflow."""

    return cast(int, struct.unpack("<I", struct.pack("<f", value))[0])


def uniform_fraction(word: int) -> float:
    """Return the exact PRNG-001 full24 fraction or refuse a value outside u32."""

    checked_word = _require_unsigned(word, _WORD_MASK, "word")
    return _round_binary32((checked_word >> 8) * (2.0**-24))
