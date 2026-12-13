"""Strict engine admission around the single shared direct storage-conversion mechanism."""

from kamerton_python_shared.data_type.scalar_conversion import (
    binary64_to_bfloat16_bits,
    binary64_to_binary32_bits,
)

from .finite_validation import (
    BFloat16Bits,
    Binary32Bits,
    Binary64Bits,
    DataTypeError,
    validate_finite,
)

_MAXIMUM_UNSIGNED_64 = (1 << 64) - 1


def convert_scalar(source_bits: int, route: Binary32Bits | BFloat16Bits) -> int:
    """Preserve nonfinite refusals before and after direct round-to-nearest-even."""
    if type(source_bits) is not int or not 0 <= source_bits <= _MAXIMUM_UNSIGNED_64:
        raise DataTypeError("scalar conversion source must be exact binary64 storage bits")
    validate_finite(source_bits, Binary64Bits())
    if type(route) is Binary32Bits:
        result = binary64_to_binary32_bits(source_bits)
    elif type(route) is BFloat16Bits:
        result = binary64_to_bfloat16_bits(source_bits)
    else:
        raise DataTypeError("scalar conversion requires a binary32 or bfloat16 route tag")
    validate_finite(result, route)
    return result
