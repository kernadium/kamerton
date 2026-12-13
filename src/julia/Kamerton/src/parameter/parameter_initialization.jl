const _PARAMETER_SCALE_MINIMUM_BITS = UInt32(0x37800000)
const _PARAMETER_SCALE_ONE_BITS = UInt32(0x3f800000)
const _BINARY32_SIGNIFICAND_MASK = UInt32(0x007fffff)
const _BINARY32_IMPLICIT_SIGNIFICAND_BIT = UInt32(0x00800000)
const _BINARY32_SIGNIFICAND_BITS = 24
const _BINARY32_DYADIC_BIAS = 150

_binary32_exponent(bits::UInt32) = Int((bits >> 23) & 0xff)
_binary32_significand(bits::UInt32) =
    _BINARY32_IMPLICIT_SIGNIFICAND_BIT | (bits & _BINARY32_SIGNIFICAND_MASK)

function _at_or_below_inverse_square_root(positive_integer::UInt32, value_bits::UInt32)
    significand = UInt128(_binary32_significand(value_bits))
    scaled_square = UInt128(positive_integer) * significand * significand
    dyadic_exponent = _binary32_exponent(value_bits) - _BINARY32_DYADIC_BIAS
    unit = UInt128(1) << (-2 * dyadic_exponent)
    return scaled_square <= unit
end

function _inverse_square_root_midpoint_comparison(
    positive_integer::UInt32,
    lower_bits::UInt32,
    upper_bits::UInt32,
)
    lower_exponent = _binary32_exponent(lower_bits) - _BINARY32_DYADIC_BIAS
    upper_exponent = _binary32_exponent(upper_bits) - _BINARY32_DYADIC_BIAS
    common_exponent = min(lower_exponent, upper_exponent)
    lower_significand =
        UInt128(_binary32_significand(lower_bits)) << (lower_exponent - common_exponent)
    upper_significand =
        UInt128(_binary32_significand(upper_bits)) << (upper_exponent - common_exponent)
    midpoint_significand = lower_significand + upper_significand
    midpoint_exponent = common_exponent - 1
    scaled_midpoint_square =
        UInt128(positive_integer) * midpoint_significand * midpoint_significand
    unit = UInt128(1) << (-2 * midpoint_exponent)
    return scaled_midpoint_square > unit ? -1 : scaled_midpoint_square < unit ? 1 : 0
end

"""Correctly round `1/sqrt(positive_integer)` directly to binary32."""
function inverse_square_root32(positive_integer)
    checked = _checked_prng_coordinate(
        positive_integer,
        UInt64(typemax(Int32)),
        "positive_integer";
        minimum = UInt64(1),
    )
    integer = UInt32(checked)
    lower = _PARAMETER_SCALE_MINIMUM_BITS
    upper = _PARAMETER_SCALE_ONE_BITS
    while lower < upper
        midpoint = lower + ((upper - lower + UInt32(1)) >> 1)
        if _at_or_below_inverse_square_root(integer, midpoint)
            lower = midpoint
        else
            upper = midpoint - UInt32(1)
        end
    end
    lower == _PARAMETER_SCALE_ONE_BITS && return 1.0f0
    upper_neighbor = lower + UInt32(1)
    comparison = _inverse_square_root_midpoint_comparison(integer, lower, upper_neighbor)
    rounded =
        comparison < 0 ? lower :
        comparison > 0 ? upper_neighbor : iseven(lower) ? lower : upper_neighbor
    return reinterpret(Float32, rounded)
end

function _round_right_to_nearest_even(value::UInt64, shift::Int)
    retained = value >> shift
    remainder_mask = (UInt64(1) << shift) - UInt64(1)
    remainder = value & remainder_mask
    halfway = UInt64(1) << (shift - 1)
    return remainder > halfway || (remainder == halfway && isodd(retained)) ?
           retained + UInt64(1) : retained
end

function _positive_normal_bits(value::Float32, role::String)
    bits = reinterpret(UInt32, value)
    exponent = _binary32_exponent(bits)
    (bits & 0x80000000) == 0 && 0 < exponent < 255 ||
        throw(RandomInputError("$role must be a positive normal binary32 value"))
    return bits
end

"""Multiply two positive normal binary32 scales with exact RNE significand arithmetic."""
function multiply_positive_normal32(left::Float32, right::Float32)
    left_bits = _positive_normal_bits(left, "left")
    right_bits = _positive_normal_bits(right, "right")
    exact_product =
        UInt64(_binary32_significand(left_bits)) * UInt64(_binary32_significand(right_bits))
    highest_bit_index = 63 - leading_zeros(exact_product)
    rounding_shift = highest_bit_index - (_BINARY32_SIGNIFICAND_BITS - 1)
    rounded_significand = _round_right_to_nearest_even(exact_product, rounding_shift)
    dyadic_exponent =
        _binary32_exponent(left_bits) + _binary32_exponent(right_bits) -
        2 * _BINARY32_DYADIC_BIAS + rounding_shift
    if rounded_significand == UInt64(1) << _BINARY32_SIGNIFICAND_BITS
        rounded_significand >>= 1
        dyadic_exponent += 1
    end
    result_exponent = dyadic_exponent + _BINARY32_DYADIC_BIAS
    0 < result_exponent < 255 || throw(
        RandomInputError(
            "parameter-scale product must remain a positive normal binary32 value",
        ),
    )
    result_bits =
        UInt32(result_exponent) << 23 |
        UInt32(rounded_significand) & _BINARY32_SIGNIFICAND_MASK
    return reinterpret(Float32, result_bits)
end

multiply_positive_normal32(::Any, ::Any) =
    throw(RandomInputError("scale factors must be exact binary32 values"))
