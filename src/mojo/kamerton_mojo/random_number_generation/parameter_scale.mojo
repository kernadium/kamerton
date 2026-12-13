"""Exact binary32 arithmetic for frozen PRNG-001 parameter scales."""

from std.memory import bitcast

from kamerton_mojo.random_number_generation.errors import RandomInputError


comptime _MINIMUM_RESULT_BITS = UInt32(0x37800000)
comptime _ONE_BITS = UInt32(0x3F800000)
comptime _SIGNIFICAND_MASK = UInt32(0x007FFFFF)
comptime _IMPLICIT_SIGNIFICAND_BIT = UInt32(0x00800000)
comptime _BINARY32_SIGNIFICAND_BITS = UInt32(24)
comptime _BINARY32_DYADIC_BIAS = Int32(150)


def _exponent(bits: UInt32) -> Int32:
    return Int32((bits >> UInt32(23)) & UInt32(0xFF))


def _significand(bits: UInt32) -> UInt32:
    return _IMPLICIT_SIGNIFICAND_BIT | (bits & _SIGNIFICAND_MASK)


def _at_or_below_inverse_square_root(
    positive_integer: UInt32, value_bits: UInt32
) -> Bool:
    var significand = UInt128(_significand(value_bits))
    var scaled_square = UInt128(positive_integer) * significand * significand
    var dyadic_exponent = _exponent(value_bits) - _BINARY32_DYADIC_BIAS
    var unit = UInt128(1) << UInt128(-2 * dyadic_exponent)
    return scaled_square <= unit


def _inverse_square_root_midpoint_comparison(
    positive_integer: UInt32, lower_bits: UInt32, upper_bits: UInt32
) -> Int8:
    var lower_exponent = _exponent(lower_bits) - _BINARY32_DYADIC_BIAS
    var upper_exponent = _exponent(upper_bits) - _BINARY32_DYADIC_BIAS
    var common_exponent = (
        lower_exponent if lower_exponent < upper_exponent else upper_exponent
    )
    var lower_significand = UInt128(_significand(lower_bits)) << UInt128(
        lower_exponent - common_exponent
    )
    var upper_significand = UInt128(_significand(upper_bits)) << UInt128(
        upper_exponent - common_exponent
    )
    var midpoint_significand = lower_significand + upper_significand
    var midpoint_exponent = common_exponent - 1
    var scaled_midpoint_square = (
        UInt128(positive_integer) * midpoint_significand * midpoint_significand
    )
    var unit = UInt128(1) << UInt128(-2 * midpoint_exponent)
    if scaled_midpoint_square > unit:
        return -1
    if scaled_midpoint_square < unit:
        return 1
    return 0


def _inverse_square_root32(
    positive_integer: Int32,
) raises RandomInputError -> Float32:
    """Correctly round `1/sqrt(positive_integer)` directly to binary32."""

    if positive_integer <= 0:
        raise RandomInputError.parameter_scale_input_not_positive
    var integer = UInt32(positive_integer)
    var lower = _MINIMUM_RESULT_BITS
    var upper = _ONE_BITS
    while lower < upper:
        var midpoint = lower + ((upper - lower + UInt32(1)) >> UInt32(1))
        if _at_or_below_inverse_square_root(integer, midpoint):
            lower = midpoint
        else:
            upper = midpoint - UInt32(1)
    if lower == _ONE_BITS:
        return 1
    var upper_neighbor = lower + UInt32(1)
    var comparison = _inverse_square_root_midpoint_comparison(
        integer, lower, upper_neighbor
    )
    var rounded = upper_neighbor
    if comparison < 0 or (comparison == 0 and (lower & UInt32(1)) == 0):
        rounded = lower
    return bitcast[DType.float32](rounded)


def _highest_bit_index(value: UInt64) -> UInt32:
    var shifted = value
    var index = UInt32(0)
    while shifted > 1:
        shifted >>= UInt64(1)
        index += 1
    return index


def _round_right_to_nearest_even(value: UInt64, shift: UInt32) -> UInt64:
    var retained = value >> UInt64(shift)
    var remainder_mask = (UInt64(1) << UInt64(shift)) - UInt64(1)
    var remainder = value & remainder_mask
    var halfway = UInt64(1) << UInt64(shift - UInt32(1))
    if remainder > halfway or (
        remainder == halfway and (retained & UInt64(1)) != 0
    ):
        return retained + 1
    return retained


def _require_positive_normal(
    value: Float32,
) raises RandomInputError -> UInt32:
    var bits = bitcast[DType.uint32](value)
    var exponent = _exponent(bits)
    if (bits & UInt32(0x80000000)) != 0 or exponent <= 0 or exponent >= 255:
        raise RandomInputError.parameter_scale_factor_not_positive_normal
    return bits


def _multiply_positive_normal32(
    left: Float32, right: Float32
) raises RandomInputError -> Float32:
    """Multiply positive normal scales with exact RNE significand arithmetic."""

    var left_bits = _require_positive_normal(left)
    var right_bits = _require_positive_normal(right)
    var exact_product = UInt64(_significand(left_bits)) * UInt64(
        _significand(right_bits)
    )
    var highest_bit_index = _highest_bit_index(exact_product)
    var rounding_shift = highest_bit_index - (_BINARY32_SIGNIFICAND_BITS - 1)
    var rounded_significand = _round_right_to_nearest_even(
        exact_product, rounding_shift
    )
    var dyadic_exponent = (
        _exponent(left_bits)
        + _exponent(right_bits)
        - 2 * _BINARY32_DYADIC_BIAS
        + Int32(rounding_shift)
    )
    if rounded_significand == UInt64(1) << UInt64(_BINARY32_SIGNIFICAND_BITS):
        rounded_significand >>= UInt64(1)
        dyadic_exponent += 1
    var result_exponent = dyadic_exponent + _BINARY32_DYADIC_BIAS
    if result_exponent <= 0 or result_exponent >= 255:
        raise RandomInputError.parameter_scale_product_out_of_range
    var result_bits = (UInt32(result_exponent) << UInt32(23)) | (
        UInt32(rounded_significand) & _SIGNIFICAND_MASK
    )
    return bitcast[DType.float32](result_bits)
