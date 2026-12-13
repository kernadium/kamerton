const _CORE_MATH_UPSTREAM_REVISION = "269440ffe229e3f825cb029f1ba89c8cdd7244da"
const _CORE_MATH_SOURCE_SHA256 = "92c878fb172d9125fb6a20e04fb2fa84f03bc4decb4f483d74bc6d13dae26067"
const _CORE_MATH_JULIA_PORT_REVISION = "julia_core_math_logf_port_v1"

# Exact CORE-MATH logf tables of the retained source (upstream revision above), which implement the
# correctly rounded binary32 log32 that PRNG-001 normal_conversion names. The arithmetic is a Julia
# projection of the retained source and preserves every Float32/Float64 conversion point and
# grouping; changing any table bit or regrouping is a contract change.
const _CORE_MATH_RECIPROCAL_TABLE_BITS = (
    0x3ff0000000000000,
    0x3fef81f820000000,
    0x3fef07c1f0000000,
    0x3fee9131ac000000,
    0x3fee1e1e1e000000,
    0x3fedae6077000000,
    0x3fed41d41d000000,
    0x3fecd85689000000,
    0x3fec71c71c000000,
    0x3fec0e0704000000,
    0x3febacf915000000,
    0x3feb4e81b5000000,
    0x3feaf286bd000000,
    0x3fea98ef60000000,
    0x3fea41a41a000000,
    0x3fe9ec8e95000000,
    0x3fe999999a000000,
    0x3fe948b0fd000000,
    0x3fe8f9c190000000,
    0x3fe8acb90f000000,
    0x3fe8618618000000,
    0x3fe8181818000000,
    0x3fe7d05f41000000,
    0x3fe78a4c81000000,
    0x3fe745d174000000,
    0x3fe702e05c000000,
    0x3fe6c16c17000000,
    0x3fe6816817000000,
    0x3fe642c859000000,
    0x3fe6058160000000,
    0x3fe5c9882c000000,
    0x3fe58ed231000000,
    0x3fe5555555000000,
    0x3fe51d07eb000000,
    0x3fe4e5e0a7000000,
    0x3fe4afd6a0000000,
    0x3fe47ae148000000,
    0x3fe446f865000000,
    0x3fe4141414000000,
    0x3fe3e22cbd000000,
    0x3fe3b13b14000000,
    0x3fe3813814000000,
    0x3fe3521cfb000000,
    0x3fe323e34a000000,
    0x3fe2f684be000000,
    0x3fe2c9fb4e000000,
    0x3fe29e412a000000,
    0x3fe27350b9000000,
    0x3fe2492492000000,
    0x3fe21fb781000000,
    0x3fe1f7047e000000,
    0x3fe1cf06ae000000,
    0x3fe1a7b961000000,
    0x3fe1811812000000,
    0x3fe15b1e5f000000,
    0x3fe135c811000000,
    0x3fe1111111000000,
    0x3fe0ecf56c000000,
    0x3fe0c97150000000,
    0x3fe0a6810a000000,
    0x3fe0842108000000,
    0x3fe0624dd3000000,
    0x3fe0410410000000,
    0x3fe0204081000000,
    0x3fe0000000000000,
)

const _CORE_MATH_LOGARITHM_TABLE_BITS = (
    0xbd23b40815cd0628,
    0x3f8fc0a890fbb514,
    0x3f9f829b1e780b98,
    0x3fa77458f532c948,
    0x3faf0a30c2114ef2,
    0x3fb341d793bbc7f7,
    0x3fb6f0d28d256172,
    0x3fba926d3a6acb89,
    0x3fbe2707722ae90c,
    0x3fc0d77e7a90896c,
    0x3fc29552f6fff036,
    0x3fc44d2b6c5b7831,
    0x3fc5ff306ee78ee7,
    0x3fc7ab890410d41c,
    0x3fc9525a9e3451c7,
    0x3fcaf3c94ed0bb06,
    0x3fcc8ff7c59a9535,
    0x3fce27076d5aedf9,
    0x3fcfb9186b5e393e,
    0x3fd0a324e38b8e6d,
    0x3fd1675cacaba398,
    0x3fd22941fc0f76ef,
    0x3fd2e8e2bc311aba,
    0x3fd3a64c56b14373,
    0x3fd4618bc31c5c4c,
    0x3fd51aad874df5b7,
    0x3fd5d1bdbea80754,
    0x3fd686c81d331238,
    0x3fd739d7f6dbcd90,
    0x3fd7eaf83c82ad4d,
    0x3fd89a3385813fe4,
    0x3fd947941aa91484,
    0x3fd9f323edbf95d5,
    0x3fda9cec9a4205d3,
    0x3fdb44f77c5c8cec,
    0x3fdbeb4d9ea71905,
    0x3fdc8ff7c69a97ab,
    0x3fdd32fe7f38e95f,
    0x3fddd46a0501c22a,
    0x3fde7442617e8511,
    0x3fdf128f5eaf0476,
    0x3fdfaf588dd8f0a8,
    0x3fe02552a5edcfc4,
    0x3fe0723e5c64de05,
    0x3fe0be72e3852947,
    0x3fe109f39d554b5c,
    0x3fe154c3d2c4d4ae,
    0x3fe19ee6b38bc834,
    0x3fe1e85f5ef03f95,
    0x3fe23130d7fabe07,
    0x3fe2795e1219afe0,
    0x3fe2c0e9ec9c8d50,
    0x3fe307d7337f0f83,
    0x3fe34e289cb4e098,
    0x3fe393e0d42e28de,
    0x3fe3d9026ad555bf,
    0x3fe41d8fe8667173,
    0x3fe4618bc1ec5d87,
    0x3fe4a4f85d303d80,
    0x3fe4e7d8127f5a75,
    0x3fe52a2d26dbc470,
    0x3fe56bf9d597f25e,
    0x3fe5ad404cb59df2,
    0x3fe5ee02a928153a,
    0x3fe62e42fefa38b4,
)

const _CORE_MATH_FAST_POLYNOMIAL_BITS =
    (0x3ff00000006342ea, 0xbfe0001f7fdc3977, 0x3fd554a4e5cae9cf)
const _CORE_MATH_REFINEMENT_POLYNOMIAL_BITS = (
    0xbfe0000000000000,
    0x3fd55555555571ca,
    0xbfd0000000002d85,
    0x3fc9999987d0c963,
    0xbfc555554059a8bb,
    0x3fc24aebcf71a38f,
    0xbfc001c73915d758,
)

_binary64(bits) = reinterpret(Float64, UInt64(bits))

function _core_math_log32(value::Float32)
    value_bits = reinterpret(UInt32, value)
    value_bits != 0 && (value_bits & 0x80000000) == 0 && value_bits < 0x7f800000 ||
        throw(RandomInputError("binary32 logarithm requires a positive finite value"))
    normalized_bits = value_bits
    if normalized_bits < (UInt32(1) << 23)
        normalization_shift = leading_zeros(normalized_bits) - 8
        normalized_bits <<= normalization_shift
        normalized_bits -= UInt32(normalization_shift << 23)
    end
    normalized_bits == (UInt32(127) << 23) && return 0.0f0

    mantissa = normalized_bits & ((UInt32(1) << 23) - 1)
    table_index = (mantissa + (UInt32(1) << 16)) >> 17
    exponent = (reinterpret(Int32, normalized_bits) >> 23) - 127
    reduced_bits = (UInt64(mantissa) | (UInt64(1023) << 23)) << 29
    table_slot = Int(table_index) + 1
    reduced =
        _binary64(reduced_bits) * _binary64(_CORE_MATH_RECIPROCAL_TABLE_BITS[table_slot]) -
        1.0
    reduced_squared = reduced * reduced
    exponent_and_table =
        exponent * _binary64(0x3fe62e42fefa39ef) +
        _binary64(_CORE_MATH_LOGARITHM_TABLE_BITS[table_slot])
    linear = exponent_and_table + reduced * _binary64(_CORE_MATH_FAST_POLYNOMIAL_BITS[1])
    quadratic =
        reduced_squared * (
            _binary64(_CORE_MATH_FAST_POLYNOMIAL_BITS[2]) +
            reduced * _binary64(_CORE_MATH_FAST_POLYNOMIAL_BITS[3])
        )
    approximation = linear + quadratic
    upper = Float32(approximation)
    lower = Float32(approximation + _binary64(0x3def060000000000))
    return upper == lower ? upper :
           _core_math_log32_refine(value, exponent, table_slot, reduced, reduced_squared)
end

function _core_math_log32_refine(
    value::Float32,
    exponent::Int,
    table_slot::Int,
    reduced::Float64,
    reduced_squared::Float64,
)
    coefficients = _CORE_MATH_REFINEMENT_POLYNOMIAL_BITS
    first_pair = _binary64(coefficients[1]) + reduced * _binary64(coefficients[2])
    second_pair = _binary64(coefficients[3]) + reduced * _binary64(coefficients[4])
    final_group =
        _binary64(coefficients[5]) +
        reduced * _binary64(coefficients[6]) +
        reduced_squared * _binary64(coefficients[7])
    nested = second_pair + reduced_squared * final_group
    refinement = reduced_squared * (first_pair + reduced_squared * nested)
    distance_bits = reinterpret(UInt32, value - 1.0f0) & 0x7fffffff
    reinterpret(Float32, distance_bits) < reinterpret(Float32, UInt32(0x3a800000)) &&
        return Float32(reduced + refinement)

    refinement -= _binary64(0x3ce0ca86c3898d00) * exponent
    refinement += reduced
    refinement +=
        _binary64(_CORE_MATH_LOGARITHM_TABLE_BITS[table_slot]) -
        _binary64(_CORE_MATH_LOGARITHM_TABLE_BITS[1])
    exponent_contribution = exponent * _binary64(0x3fe62e42fefa3a00)
    approximation = exponent_contribution + refinement
    upper = Float32(approximation)
    approximation_bits = reinterpret(UInt64, approximation)
    if (approximation_bits & ((UInt64(1) << 28) - 1)) == 0
        residual = exponent_contribution - approximation + refinement
        upper = Float32(approximation + residual * 64.0)
    end
    return upper
end

function _strict_divide32(numerator::Float32, denominator::Float32)
    isfinite(numerator) && isfinite(denominator) ||
        throw(RandomInputError("binary32 division requires finite values"))
    (reinterpret(UInt32, denominator) & 0x7fffffff) != 0 ||
        throw(RandomInputError("binary32 division denominator must be nonzero"))
    return numerator / denominator
end

function _strict_square_root32(value::Float32)
    isfinite(value) ||
        throw(RandomInputError("binary32 square root requires a finite value"))
    bits = reinterpret(UInt32, value)
    (bits & 0x80000000) == 0 ||
        (bits & 0x7fffffff) == 0 ||
        throw(RandomInputError("binary32 square root requires a nonnegative value"))
    return sqrt(value)
end
