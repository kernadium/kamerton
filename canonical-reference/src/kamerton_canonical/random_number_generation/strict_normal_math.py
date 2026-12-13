"""Pinned canonical provider for PRNG-001 sampler-local binary32 math."""

import struct
from typing import Final, cast, final

from ..data_type import binary32
from .errors import RandomInputError

_BINARY32_FRACTION_BITS: Final = 23
_BINARY32_SIGN_BIT: Final = 1 << 31
_BINARY32_EXPONENT_MASK: Final = 0xFF


def _checked_binary32_bits(value: float, name: str) -> int:
    if type(value) is not float:
        raise RandomInputError(f"{name} must be a finite binary32 value")
    try:
        raw_bits = cast(int, struct.unpack("<I", struct.pack("<f", value))[0])
    except OverflowError as error:
        raise RandomInputError(f"{name} must be a finite binary32 value") from error
    exponent_field = (raw_bits >> _BINARY32_FRACTION_BITS) & _BINARY32_EXPONENT_MASK
    if exponent_field == _BINARY32_EXPONENT_MASK or binary32.binary32_from_bits(raw_bits) != value:
        raise RandomInputError(f"{name} must be a finite binary32 value")
    return raw_bits


@final
class CanonicalNormalMath:
    """Provide the pinned dual-precision PRNG-001 binary32 math witness."""

    __slots__ = ()

    def __init__(self) -> None:
        binary32.require_pinned_mpmath()

    @property
    def identity(self) -> str:
        """Return the implementation identity attached to normal-conversion evidence."""

        return "mpmath_1_3_0_dual_256_512_binary32_rne_v1"

    def log32(self, value: float) -> float:
        """Return correctly rounded binary32 log for a positive finite binary32 input."""

        raw_bits = _checked_binary32_bits(value, "log32 value")
        if raw_bits & 0x7FFF_FFFF == 0 or raw_bits & _BINARY32_SIGN_BIT:
            raise RandomInputError("log32 value must be positive")
        return binary32.binary32_from_bits(binary32.stable_operation_bits("log", (raw_bits,)))

    def div32(self, numerator: float, denominator: float) -> float:
        """Return correctly rounded binary32 division for finite binary32 operands."""

        numerator_bits = _checked_binary32_bits(numerator, "div32 numerator")
        denominator_bits = _checked_binary32_bits(denominator, "div32 denominator")
        if denominator_bits & 0x7FFF_FFFF == 0:
            raise RandomInputError("div32 denominator must be nonzero")
        if numerator_bits & 0x7FFF_FFFF == 0:
            sign = (numerator_bits ^ denominator_bits) & _BINARY32_SIGN_BIT
            return binary32.binary32_from_bits(sign)
        return binary32.binary32_from_bits(
            binary32.stable_operation_bits("divide", (numerator_bits, denominator_bits))
        )

    def sqrt32(self, value: float) -> float:
        """Return correctly rounded binary32 square root for a nonnegative finite input."""

        raw_bits = _checked_binary32_bits(value, "sqrt32 value")
        if raw_bits & _BINARY32_SIGN_BIT and raw_bits & 0x7FFF_FFFF:
            raise RandomInputError("sqrt32 value must be nonnegative")
        if raw_bits & 0x7FFF_FFFF == 0:
            return value
        return binary32.binary32_from_bits(
            binary32.stable_operation_bits("square_root", (raw_bits,))
        )


__all__ = ["CanonicalNormalMath"]
