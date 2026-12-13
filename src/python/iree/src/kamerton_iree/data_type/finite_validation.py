"""Backend-free finite validation for exact floating storage bits."""

from __future__ import annotations

from dataclasses import dataclass


class DataTypeError(ValueError):
    """Typed refusal for an invalid data-type request."""


class NonFiniteError(DataTypeError):
    """Typed refusal for a nonfinite floating representation."""


@dataclass(frozen=True, slots=True)
class Binary64Bits:
    """Strong route tag for IEEE-754 binary64 storage bits."""


@dataclass(frozen=True, slots=True)
class Binary32Bits:
    """Strong route tag for IEEE-754 binary32 storage bits."""


@dataclass(frozen=True, slots=True)
class BFloat16Bits:
    """Strong route tag for bfloat16 storage bits."""


@dataclass(frozen=True, slots=True)
class _FiniteFormat:
    bit_count: int
    exponent_mask: int
    identifier: str


_BINARY64 = _FiniteFormat(64, 0x7FF0000000000000, "binary64")
_BINARY32 = _FiniteFormat(32, 0x7F800000, "binary32")
_BFLOAT16 = _FiniteFormat(16, 0x7F80, "bfloat16")


def _finite_format(route: object) -> _FiniteFormat:
    if type(route) is Binary64Bits:
        return _BINARY64
    if type(route) is Binary32Bits:
        return _BINARY32
    if type(route) is BFloat16Bits:
        return _BFLOAT16
    raise DataTypeError("finite validation requires a binary64, binary32, or bfloat16 route tag")


def validate_finite(
    bits: int,
    route: Binary64Bits | Binary32Bits | BFloat16Bits,
) -> None:
    """Accept an in-range finite encoding without changing its exact bits."""
    finite_format = _finite_format(route)
    maximum_bits = (1 << finite_format.bit_count) - 1
    if type(bits) is not int or not 0 <= bits <= maximum_bits:
        raise DataTypeError(
            f"finite-validation source must be exact {finite_format.identifier} storage bits"
        )
    if bits & finite_format.exponent_mask == finite_format.exponent_mask:
        raise NonFiniteError(f"{finite_format.identifier} value must be finite")
