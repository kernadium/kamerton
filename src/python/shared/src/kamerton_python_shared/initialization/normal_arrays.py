"""Whole-matrix PRNG-001 initial normals: the family's one vectorized host mechanism.

It is a faster, vectorized form of the scalar doorway, written once for the three Python
engines. It evaluates exactly the reference's steps (canonical random_number_generation philox.py,
uniform.py and normal.py) over numpy arrays: Philox4x32-10 words, full24 fractions, the
Marsaglia polar attempt and every binary32 rounding, so its bytes equal the scalar doorway's.
A binary64 logarithm settles each binary32 log32 result through an error interval; the rare
unsettled element, and only it, takes the reference log32 through the family doorway.
"""

from typing import Final

import numpy as np
from kamerton_python_shared import random_number_generation
from numpy.typing import NDArray

type Words = NDArray[np.uint64]
type Block = tuple[Words, Words, Words, Words]

_WORD_MASK: Final = 0xFFFF_FFFF
_MAXIMUM_UNSIGNED_64: Final = 0xFFFF_FFFF_FFFF_FFFF
# The same word mask and high-word shift as numpy uint64 scalars, so array arithmetic stays uint64.
_WORD_MASK_COLUMN: Final = np.uint64(_WORD_MASK)
_WORD_SHIFT: Final = np.uint64(32)
# Philox4x32-10 constants (Salmon et al., SC11 "Parallel random numbers: as easy as 1, 2, 3",
# Random123 philox.h), the same values as canonical random_number_generation/philox.py.
_MULTIPLIER_ZERO: Final = np.uint64(0xD251_1F53)
_MULTIPLIER_ONE: Final = np.uint64(0xCD9E_8D57)
_KEY_INCREMENT_ZERO: Final = 0x9E37_79B9
_KEY_INCREMENT_ONE: Final = 0xBB67_AE85
_ROUND_COUNT: Final = 10
# PRNG-001 indexed-normal map (canonical normal.py normal_address): attempts 2j and 2j + 1 use
# stream base + 128 * ordinal + j, lanes (0, 1) then (2, 3) of the element's one block.
_NORMAL_STREAM_BASE: Final = 0x1800_0000_0000_0000
_NORMAL_STREAMS_PER_MATRIX: Final = 128
_MAXIMUM_RANDOM_MATRIX_ORDINAL: Final = 300_000_001
_FIRST_LANES: Final = (0, 2)
# PRNG-001 full24 conversion (canonical uniform.py): the top 24 word bits times 2**-24.
_FRACTION_SHIFT: Final = np.uint64(8)
_FRACTION_SCALE: Final = 2.0**-24
# Relative half-width of an interval certain to hold the exact logarithm. numpy's binary64 log
# errs by a few units of 2**-52 relative; 2**-40 is over a thousand times wider. An element whose
# interval spans a binary32 rounding boundary takes the reference log32 (about 1 in 2**16).
_LOG_INTERVAL: Final = 2.0**-40
# Elements per pass: bounds each temporary array to 2 MiB while amortizing numpy dispatch.
_CHUNK_ELEMENTS: Final = 1 << 18


def philox4x32_10_columns(counter: Block, key: tuple[int, int]) -> Block:
    """Return the ten-round Philox4x32 permutation of every column of unsigned 32-bit words."""
    zero, one, two, three = counter
    key_zero, key_one = key
    for _ in range(_ROUND_COUNT):
        product_zero = zero * _MULTIPLIER_ZERO
        product_one = two * _MULTIPLIER_ONE
        zero, one, two, three = (
            (product_one >> _WORD_SHIFT) ^ one ^ np.uint64(key_zero),
            product_one & _WORD_MASK_COLUMN,
            (product_zero >> _WORD_SHIFT) ^ three ^ np.uint64(key_one),
            product_zero & _WORD_MASK_COLUMN,
        )
        key_zero = (key_zero + _KEY_INCREMENT_ZERO) & _WORD_MASK
        key_one = (key_one + _KEY_INCREMENT_ONE) & _WORD_MASK
    return zero, one, two, three


def philox4x32_10_block(
    counter: tuple[int, int, int, int], key: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Run one official known-answer block through the vectorized permutation."""
    for word in (*counter, *key):
        if type(word) is not int or not 0 <= word <= _WORD_MASK:
            raise random_number_generation.RandomInputError("Philox word is out of range")
    columns = tuple(np.array([word], dtype=np.uint64) for word in counter)
    zero, one, two, three = philox4x32_10_columns(
        (columns[0], columns[1], columns[2], columns[3]), key
    )
    return int(zero[0]), int(one[0]), int(two[0]), int(three[0])


def _binary32(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Round binary64 values to nearest-even binary32, as canonical uniform._round_binary32."""
    return values.astype(np.float32).astype(np.float64)


def _coordinate(words: Words) -> NDArray[np.float64]:
    fraction = (words >> _FRACTION_SHIFT).astype(np.float64) * _FRACTION_SCALE
    return _binary32(_binary32(2.0 * fraction) - 1.0)


def _log32(
    values: NDArray[np.float64], normal_math: random_number_generation.CanonicalNormalMath
) -> NDArray[np.float64]:
    estimate = np.log(values)
    rounded = estimate.astype(np.float32)
    below = (estimate * (1.0 + _LOG_INTERVAL)).astype(np.float32)
    above = (estimate * (1.0 - _LOG_INTERVAL)).astype(np.float32)
    for index in np.flatnonzero(below != above):
        rounded[index] = normal_math.log32(float(values[index]))
    return rounded.astype(np.float64)


def _polar_attempt(
    first_words: Words,
    second_words: Words,
    normal_math: random_number_generation.CanonicalNormalMath,
) -> tuple[NDArray[np.bool_], NDArray[np.uint32]]:
    """Mirror canonical normal._marsaglia_attempt_at_address for every column at once."""
    first = _coordinate(first_words)
    second = _coordinate(second_words)
    radius_squared = _binary32(_binary32(first * first) + _binary32(second * second))
    accepted = (radius_squared > 0.0) & (radius_squared < 1.0)
    radius_squared = radius_squared[accepted]
    numerator = _binary32(-2.0 * _log32(radius_squared, normal_math))
    # binary64 quotient and root round once more to binary32 without error: 53 >= 2 * 24 + 2
    # (Figueroa, "When is double rounding innocuous?", SIGNUM Newsletter 30(3), 1995).
    multiplier = _binary32(np.sqrt(_binary32(numerator / radius_squared)))
    value = (first[accepted] * multiplier).astype(np.float32)
    return accepted, value.view(np.uint32)


def _require_address(key: int, ordinal: int) -> None:
    if type(key) is not int or not 0 <= key <= _MAXIMUM_UNSIGNED_64:
        raise random_number_generation.RandomInputError("key is out of range")
    if type(ordinal) is not int or not 0 <= ordinal <= _MAXIMUM_RANDOM_MATRIX_ORDINAL:
        raise random_number_generation.RandomInputError("random_matrix_ordinal is out of range")


def indexed_normal_bits(
    key: int,
    ordinal: int,
    elements: Words,
    normal_math: random_number_generation.CanonicalNormalMath,
) -> NDArray[np.uint32]:
    """Return canonical normal_conversion binary32 bits for each element index of one matrix."""
    _require_address(key, ordinal)
    result = np.zeros(elements.shape, dtype=np.uint32)
    pending = np.arange(elements.size)
    for pair in range(_NORMAL_STREAMS_PER_MATRIX):
        if pending.size == 0:
            return result
        stream = _NORMAL_STREAM_BASE + ordinal * _NORMAL_STREAMS_PER_MATRIX + pair
        counters = elements[pending]
        block = philox4x32_10_columns(
            (
                counters & _WORD_MASK_COLUMN,
                counters >> _WORD_SHIFT,
                np.full(pending.size, stream & _WORD_MASK, dtype=np.uint64),
                np.full(pending.size, stream >> 32, dtype=np.uint64),
            ),
            (key & _WORD_MASK, key >> 32),
        )
        for lane in _FIRST_LANES:
            accepted, bits = _polar_attempt(block[lane], block[lane + 1], normal_math)
            result[pending[accepted]] = bits
            rejected = ~accepted
            pending = pending[rejected]
            block = (block[0][rejected], block[1][rejected], block[2][rejected], block[3][rejected])
    if pending.size:
        raise random_number_generation.NormalSamplerWindowExhaustedError(
            "normal_sampler_window_exhausted"
        )
    return result


def matrix_normal_bits(
    key: int,
    ordinal: int,
    element_count: int,
    normal_math: random_number_generation.CanonicalNormalMath,
) -> NDArray[np.uint32]:
    """Return the row-major normals of one random matrix, element indices 0 .. count - 1."""
    result = np.empty(element_count, dtype=np.uint32)
    for start in range(0, element_count, _CHUNK_ELEMENTS):
        stop = min(element_count, start + _CHUNK_ELEMENTS)
        elements = np.arange(start, stop, dtype=np.uint64)
        result[start:stop] = indexed_normal_bits(key, ordinal, elements, normal_math)
    return result


def scaled_binary32_bits(normal_bits: NDArray[np.uint32], scale_bits: int) -> NDArray[np.uint32]:
    """Return canonical binary32.multiply_binary32_bits(normal, scale) for every normal."""
    scale = float(np.array([scale_bits], dtype=np.uint32).view(np.float32)[0])
    # The binary64 product of two binary32 values is exact, so one cast rounds it correctly.
    exact = normal_bits.view(np.float32).astype(np.float64) * scale
    with np.errstate(over="ignore"):
        bits = exact.astype(np.float32).view(np.uint32)
    # The reference's exact-ratio rounding returns +0 for an exactly zero product; a nonzero
    # product that rounds to zero keeps its sign, as the cast does.
    bits[exact == 0.0] = 0
    return bits


__all__ = [
    "indexed_normal_bits",
    "matrix_normal_bits",
    "philox4x32_10_block",
    "philox4x32_10_columns",
    "scaled_binary32_bits",
]
