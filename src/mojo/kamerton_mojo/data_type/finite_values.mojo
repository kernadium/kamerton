"""NUMERICS-001 finite-value validation without payload changes."""

from std.math import isfinite

from kamerton_mojo.data_type.errors import DataTypeError

comptime _BINARY32_EXPONENT_MASK = UInt32(0x7F800000)
comptime _BFLOAT16_EXPONENT_MASK = UInt16(0x7F80)


def validate_finite(value: Float64) raises DataTypeError:
    """Validate one binary64 scalar without changing its payload."""
    if not isfinite(value):
        raise DataTypeError.non_finite_value


def validate_finite(value: Float32) raises DataTypeError:
    """Validate one binary32 scalar without changing its payload."""
    if not isfinite(value):
        raise DataTypeError.non_finite_value


def _validate_binary32_bits(bits: UInt32) raises DataTypeError:
    """Validate one exact binary32 payload without canonicalizing a NaN."""
    if (bits & _BINARY32_EXPONENT_MASK) == _BINARY32_EXPONENT_MASK:
        raise DataTypeError.non_finite_value


def _validate_bfloat16_bits(bits: UInt16) raises DataTypeError:
    """Validate one exact bfloat16 payload without widening it."""
    if (bits & _BFLOAT16_EXPONENT_MASK) == _BFLOAT16_EXPONENT_MASK:
        raise DataTypeError.non_finite_value
