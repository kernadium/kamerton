"""Derived two-term dot-product arguments whose result word reveals fp32 FMA contraction.

derived: the product (1 + 2^-12)^2 = 1 + 2^-11 + 2^-24 needs 25 significand bits. Rounded on its
own (ties to even) it becomes 1 + 2^-11 and cancels the exact first product -(1 + 2^-11) to +0.0.
Contracted into one fused multiply-add it keeps the 2^-24 tail. So an uncontracted evaluation
publishes 0x00000000 and a contracted one publishes 0x33800000 (2^-24). With two terms the
summation order cannot change the uncontracted word, so this KAT detects contraction only.
"""

from __future__ import annotations

import struct
from fractions import Fraction
from typing import Final

import numpy as np

# derived: exact binary32 values; the first product is exact, the second is not.
FIRST_LEFT: Final = -(1.0 + 2.0**-11)
FIRST_RIGHT: Final = 1.0
SECOND_LEFT: Final = 1.0 + 2.0**-12
SECOND_RIGHT: Final = 1.0 + 2.0**-12
LEFT: Final = (FIRST_LEFT, SECOND_LEFT)
RIGHT: Final = (FIRST_RIGHT, SECOND_RIGHT)
UNCONTRACTED_WORD: Final = 0x00000000
CONTRACTED_WORD: Final = 0x33800000


def binary32_word(value: float | np.float32) -> int:
    """Return the IEEE binary32 encoding of one value that is already binary32."""

    word: int = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    return word


def uncontracted_dot() -> np.float32:
    """Ascending accumulation with every product and every sum rounded to binary32."""

    accumulator = np.float32(0.0)
    for left, right in zip(LEFT, RIGHT, strict=True):
        product = np.float32(np.float32(left) * np.float32(right))
        accumulator = np.float32(accumulator + product)
    return accumulator


def contracted_dot() -> Fraction:
    """Ascending fused multiply-adds: each step rounds once, from the exact product plus sum."""

    accumulator = Fraction(0)
    for left, right in zip(LEFT, RIGHT, strict=True):
        exact = Fraction(left) * Fraction(right) + accumulator
        accumulator = Fraction(float(np.float32(float(exact))))
        # derived: every exact value here is dyadic with at most 25 significant bits, so the
        # binary64 intermediate is exact and the binary32 conversion is the single rounding.
        assert Fraction(float(exact)) == exact
    return accumulator
