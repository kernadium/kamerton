"""Exact binary64-to-bfloat16 round-to-nearest-even conversion.

NUMERICS-001 evaluates canonical mixed-precision stores in binary64 and rounds once to the
requested compute dtype.  This module therefore converts the binary64 payload directly instead of
passing through binary32, which can double-round values beside a bfloat16 midpoint.
"""

import struct
from typing import Final, cast

_BFLOAT16_MAXIMUM: Final = 0xFFFF  # contract: complete unsigned bfloat16 storage domain.
_BFLOAT16_SIGN: Final = 0x8000  # contract: IEEE bfloat16 sign-bit position.
_BFLOAT16_INFINITY: Final = 0x7F80  # contract: IEEE bfloat16 positive infinity.
_BFLOAT16_FRACTION: Final = 0x007F  # contract: seven stored bfloat16 fraction bits.
_CANONICAL_NAN: Final = 0x7FC0  # contract: payload-free quiet NaN used only outside strict output.
_BINARY64_EXPONENT: Final = 0x7FF  # contract: IEEE binary64 all-ones exponent.
_BINARY64_FRACTION: Final = (1 << 52) - 1  # contract: 52 stored binary64 fraction bits.
_BINARY64_EXPONENT_BIAS: Final = 1023  # contract: IEEE binary64 exponent bias.
_BFLOAT16_EXPONENT_BIAS: Final = 127  # contract: IEEE bfloat16 exponent bias.
_BFLOAT16_MINIMUM_NORMAL_EXPONENT: Final = -126  # derived: 1 minus the bfloat16 bias.
_BFLOAT16_MAXIMUM_NORMAL_EXPONENT: Final = 127  # derived: 254 minus the bfloat16 bias.
_BFLOAT16_HALF_MINIMUM_SUBNORMAL_EXPONENT: Final = -134  # derived: half of 2**-133.
_NORMAL_SIGNIFICAND_SHIFT: Final = 45  # derived: 53 binary64 bits minus 8 bfloat16 bits.
_SUBNORMAL_SHIFT_OFFSET: Final = 81  # derived: 133 minus 52 binary64 fraction bits.
_BFLOAT16_HIDDEN_BIT: Final = 1 << 7  # derived: one followed by seven fraction bits.
_BFLOAT16_SIGNIFICAND_OVERFLOW: Final = 1 << 8  # derived: carry beyond eight significand bits.


def _require_bfloat16_bits(bits: int) -> int:
    if isinstance(bits, bool) or not isinstance(bits, int):
        raise TypeError("bfloat16_bits must be an unsigned 16-bit integer")
    if not 0 <= bits <= _BFLOAT16_MAXIMUM:
        raise ValueError("bfloat16_bits is out of range")
    return bits


def _round_unsigned_right(value: int, shift: int, *, tie_to_odd: bool = False) -> int:
    if type(tie_to_odd) is not bool:
        raise TypeError("tie_to_odd must be boolean")
    divisor = 1 << shift
    quotient, remainder = divmod(value, divisor)
    halfway = divisor >> 1
    if remainder > halfway:
        return quotient + 1
    if remainder == halfway:
        tie_up = (quotient & 1) == 0 if tie_to_odd else bool(quotient & 1)
        return quotient + 1 if tie_up else quotient
    return quotient


def _round_finite_binary64(
    sign: int, exponent: int, fraction: int, *, tie_to_odd: bool = False
) -> int:
    unbiased_exponent = exponent - _BINARY64_EXPONENT_BIAS
    significand = (1 << 52) | fraction
    if unbiased_exponent > _BFLOAT16_MAXIMUM_NORMAL_EXPONENT:
        return sign | _BFLOAT16_INFINITY
    if unbiased_exponent < _BFLOAT16_MINIMUM_NORMAL_EXPONENT:
        if unbiased_exponent < _BFLOAT16_HALF_MINIMUM_SUBNORMAL_EXPONENT:
            return sign
        subnormal_shift = -unbiased_exponent - _SUBNORMAL_SHIFT_OFFSET
        rounded_subnormal = _round_unsigned_right(
            significand, subnormal_shift, tie_to_odd=tie_to_odd
        )
        return sign | rounded_subnormal

    rounded_significand = _round_unsigned_right(
        significand, _NORMAL_SIGNIFICAND_SHIFT, tie_to_odd=tie_to_odd
    )
    if rounded_significand == _BFLOAT16_SIGNIFICAND_OVERFLOW:
        unbiased_exponent += 1
        rounded_significand = _BFLOAT16_HIDDEN_BIT
        if unbiased_exponent > _BFLOAT16_MAXIMUM_NORMAL_EXPONENT:
            return sign | _BFLOAT16_INFINITY
    stored_exponent = (unbiased_exponent + _BFLOAT16_EXPONENT_BIAS) << 7
    return sign | stored_exponent | (rounded_significand & _BFLOAT16_FRACTION)


def _encode_bfloat16_bits_from_float64(value: float, *, tie_to_odd: bool) -> int:
    if not isinstance(value, float):
        raise TypeError("value must be a binary64 float")
    if type(tie_to_odd) is not bool:
        raise TypeError("tie_to_odd must be boolean")
    binary64_bits = cast(int, struct.unpack("<Q", struct.pack("<d", value))[0])
    sign = (binary64_bits >> 48) & _BFLOAT16_SIGN
    exponent = (binary64_bits >> 52) & _BINARY64_EXPONENT
    fraction = binary64_bits & _BINARY64_FRACTION

    if exponent == _BINARY64_EXPONENT:
        rounded_bits = sign | _BFLOAT16_INFINITY if fraction == 0 else _CANONICAL_NAN
    elif exponent == 0:
        rounded_bits = sign
    else:
        rounded_bits = _round_finite_binary64(sign, exponent, fraction, tie_to_odd=tie_to_odd)
    return rounded_bits


def bfloat16_bits_from_float64(value: float) -> int:
    """Round one CPython binary64 value directly to canonical bfloat16 bits.

    Signed zero and infinities retain their signs.  NUMERICS-001 makes NaN payload equality
    non-authoritative and ordinary execution rejects non-finite graph values, so every diagnostic
    NaN is normalized to one positive quiet NaN rather than exposing a payload contract.
    """

    return _encode_bfloat16_bits_from_float64(value, tie_to_odd=False)


def _bfloat16_bits_from_float64_ties_odd(value: float) -> int:
    """Round one CPython binary64 value to bfloat16 bits using ties-to-odd at exact midpoints.

    Private reference-variant helper used strictly by TOL-001 variant ``T``
    (``T_H2_gemm``) at BF16 GEMM output store boundaries: at an exact binary64 halfway tie between
    two adjacent bfloat16 encodings (normal or subnormal), returns the other bfloat16 neighbour;
    every non-tie, signed zero, infinity, and NaN agrees identically with
    ``bfloat16_bits_from_float64``.
    """

    return _encode_bfloat16_bits_from_float64(value, tie_to_odd=True)


def float64_from_bfloat16_bits(bfloat16_bits: int) -> float:
    """Decode canonical bfloat16 storage exactly into a CPython binary64 value."""

    checked_bits = _require_bfloat16_bits(bfloat16_bits)
    exponent = checked_bits & _BFLOAT16_INFINITY
    fraction = checked_bits & _BFLOAT16_FRACTION
    canonical_bits = _CANONICAL_NAN if exponent == _BFLOAT16_INFINITY and fraction else checked_bits
    binary32_bits = canonical_bits << 16
    return cast(float, struct.unpack("<f", struct.pack("<I", binary32_bits))[0])
