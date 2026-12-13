"""Direct scalar round-to-nearest-even conversion facade."""

from kamerton_mojo.data_type.element_data_type import ElementDataType
from kamerton_mojo.data_type.errors import DataTypeError


comptime _BINARY64_FRACTION_MASK = UInt64(0x000FFFFFFFFFFFFF)
comptime _BINARY64_EXPONENT_MASK = Int(0x7FF)
comptime _BINARY64_EXPONENT_BIAS = 1023


def _round_right_to_nearest_even(value: UInt64, shift: Int) -> UInt64:
    var quantum = UInt64(1) << UInt64(shift)
    var quotient = value >> UInt64(shift)
    var remainder = value & (quantum - UInt64(1))
    var midpoint = quantum >> UInt64(1)
    if remainder > midpoint or (remainder == midpoint and (quotient & 1) != 0):
        return quotient + 1
    return quotient


def _convert(
    source_bits: UInt64,
    fraction_bit_count: Int,
    sign_mask: UInt64,
    infinity: UInt64,
    canonical_nan: UInt64,
) -> UInt64:
    var sign = sign_mask if (source_bits >> UInt64(63)) != 0 else UInt64(0)
    var stored_exponent = Int(
        (source_bits >> UInt64(52)) & UInt64(_BINARY64_EXPONENT_MASK)
    )
    var fraction = source_bits & _BINARY64_FRACTION_MASK
    if stored_exponent == _BINARY64_EXPONENT_MASK:
        return sign | (infinity if fraction == 0 else canonical_nan)
    if stored_exponent == 0:
        return sign

    var exponent = stored_exponent - _BINARY64_EXPONENT_BIAS
    if exponent > 127:
        return sign | infinity
    var significand = (UInt64(1) << UInt64(52)) | fraction
    if exponent < -126:
        var half_minimum_subnormal_exponent = -126 - fraction_bit_count - 1
        if exponent < half_minimum_subnormal_exponent:
            return sign
        var shift = 52 - 126 - fraction_bit_count - exponent
        return sign | _round_right_to_nearest_even(significand, shift)

    var shift = 52 - fraction_bit_count
    var rounded = _round_right_to_nearest_even(significand, shift)
    var hidden_bit = UInt64(1) << UInt64(fraction_bit_count)
    if rounded == hidden_bit << UInt64(1):
        exponent += 1
        rounded = hidden_bit
        if exponent > 127:
            return sign | infinity
    var target_exponent = UInt64(exponent + 127) << UInt64(fraction_bit_count)
    return sign | target_exponent | (rounded & (hidden_bit - UInt64(1)))


def _binary64_to_binary32_bits(source_bits: UInt64) -> UInt32:
    """Convert directly without an intermediate binary32 value."""
    return UInt32(
        _convert(
            source_bits,
            23,
            UInt64(0x80000000),
            UInt64(0x7F800000),
            UInt64(0x7FC00000),
        )
    )


def _binary64_to_bfloat16_bits(source_bits: UInt64) -> UInt16:
    """Convert directly without a double-rounding binary32 route."""
    return UInt16(
        _convert(
            source_bits,
            7,
            UInt64(0x8000),
            UInt64(0x7F80),
            UInt64(0x7FC0),
        )
    )


def convert_scalar(
    source_bits: UInt64,
    source_data_type: ElementDataType,
    destination_data_type: ElementDataType,
) raises DataTypeError -> UInt64:
    """Convert one exact fp64 payload through a disclosed direct-RNE route."""
    if source_data_type.identifier() != "fp64":
        raise DataTypeError.unsupported_source_dtype
    if destination_data_type.identifier() == "fp32":
        return UInt64(_binary64_to_binary32_bits(source_bits))
    if destination_data_type.identifier() == "bf16":
        return UInt64(_binary64_to_bfloat16_bits(source_bits))
    raise DataTypeError.unsupported_destination_dtype
