function _round_binary64_normal_destination(
    source_significand,
    source_exponent,
    destination_fraction_bits,
    destination_precision,
    destination_sign,
)
    rounded = _round_shift_right(source_significand, 53 - destination_precision)
    destination_exponent = source_exponent
    if rounded == (BigInt(1) << destination_precision)
        rounded >>= 1
        destination_exponent += 1
    end
    if destination_exponent > 127
        return destination_sign | (UInt64(0xff) << destination_fraction_bits)
    end
    exponent_field = UInt64(destination_exponent + 127)
    fraction_field = UInt64(rounded - (BigInt(1) << destination_fraction_bits))
    return destination_sign | (exponent_field << destination_fraction_bits) | fraction_field
end

# Semantic dtype identity is independent of every persisted-format encoding.
@enum TensorDType begin
    FP16
    BF16
    FP32
    FP64
    UINT8
    INT8
    UINT32
    UINT64
end

struct BFloat16
    bits::UInt16
end

destination_bits(value::Float32) = reinterpret(UInt32, value)
destination_bits(value::BFloat16) = value.bits

function _require_finite(value::Union{Float16,Float32,Float64})
    isfinite(value) ||
        throw(DataTypeError(:non_finite, "numeric input contains a non-finite value"))
    return nothing
end

function _require_finite(value::BFloat16)
    value.bits & UInt16(0x7f80) != UInt16(0x7f80) ||
        throw(DataTypeError(:non_finite, "numeric input contains a non-finite value"))
    return nothing
end

function _require_finite(::Union{UInt8,Int8,UInt32,UInt64})
    return nothing
end

_require_finite(::Any) = throw(
    DataTypeError("finite validation requires one value from the closed numeric dtype set"),
)

function _binary64_to_binary32_bits(source_bits::UInt64)
    return _round_binary64_bits(source_bits, 23)
end

function _binary64_to_bfloat16_bits(source_bits::UInt64)
    return _round_binary64_bits(source_bits, 7)
end

function _round_binary64_bits(source_bits::UInt64, destination_fraction_bits::Int)
    sign = source_bits >> 63
    source_exponent_bits = Int((source_bits >> 52) & 0x7ff)
    source_fraction = source_bits & UInt64(0x000f_ffff_ffff_ffff)
    destination_sign = sign << (destination_fraction_bits + 8)
    if source_exponent_bits == 0x7ff
        source_fraction == 0 || throw(
            DataTypeError(
                "non-finite conversion source requires checked-operator refusal before conversion",
            ),
        )
        return destination_sign | (UInt64(0xff) << destination_fraction_bits)
    elseif source_exponent_bits == 0 && source_fraction == 0
        return destination_sign
    end

    source_significand =
        source_exponent_bits == 0 ? BigInt(source_fraction) :
        BigInt((UInt64(1) << 52) | source_fraction)
    source_exponent = source_exponent_bits == 0 ? -1022 : source_exponent_bits - 1023
    destination_precision = destination_fraction_bits + 1
    if source_exponent >= -126
        return _round_binary64_normal_destination(
            source_significand,
            source_exponent,
            destination_fraction_bits,
            destination_precision,
            destination_sign,
        )
    end

    subnormal_shift = 52 - destination_fraction_bits - source_exponent - 126
    rounded = _round_shift_right(source_significand, subnormal_shift)
    if rounded >= (BigInt(1) << destination_fraction_bits)
        return destination_sign | (UInt64(1) << destination_fraction_bits)
    end
    return destination_sign | UInt64(rounded)
end

function _round_shift_right(value::BigInt, shift::Int)
    shift <= 0 && return value << -shift
    quotient = value >> shift
    remainder = value - (quotient << shift)
    halfway = BigInt(1) << (shift - 1)
    if remainder > halfway || (remainder == halfway && isodd(quotient))
        quotient += 1
    end
    return quotient
end
