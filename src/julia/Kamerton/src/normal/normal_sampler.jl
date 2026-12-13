function _convert_normal_word_pair(first_word::UInt32, second_word::UInt32)
    first = uniform_fraction(first_word)
    second = uniform_fraction(second_word)
    first_coordinate = Float32(Float32(2.0f0 * first) - 1.0f0)
    second_coordinate = Float32(Float32(2.0f0 * second) - 1.0f0)
    first_squared = Float32(first_coordinate * first_coordinate)
    second_squared = Float32(second_coordinate * second_coordinate)
    radius_squared = Float32(first_squared + second_squared)
    0.0f0 < radius_squared < 1.0f0 || return nothing
    logarithm = _core_math_log32(radius_squared)
    numerator = Float32(-2.0f0 * logarithm)
    quotient = _strict_divide32(numerator, radius_squared)
    multiplier = _strict_square_root32(quotient)
    return Float32(first_coordinate * multiplier)
end

function _bounded_normal_conversion(address_at, checked_key::UInt64)
    for attempt = UInt64(0):(_MAXIMUM_SAMPLER_ATTEMPTS-UInt64(1))
        address = address_at(attempt)
        first_word = _philox_word_at(
            checked_key,
            address.stream_id,
            address.block_counter,
            address.first_lane,
        )
        second_word = _philox_word_at(
            checked_key,
            address.stream_id,
            address.block_counter,
            address.second_lane,
        )
        converted = _convert_normal_word_pair(first_word, second_word)
        converted === nothing || return converted
    end
    throw(NormalSamplerWindowExhausted())
end

function _require_strict_normal_math()
    _STRICT_NORMAL_MATH_IS_SUPPORTED[] || throw(
        CapabilityRefused(
            "the pinned Julia runtime failed the strict binary32 normal-math battery",
        ),
    )
    return nothing
end

"""Convert one immutable PRNG-001 coordinate to its exact binary32 normal value."""
function normal_conversion(; key, random_matrix_ordinal, element_index)
    _require_strict_normal_math()
    checked_key = _checked_random_u64(key, "key")
    ordinal = _checked_prng_coordinate(
        random_matrix_ordinal,
        _MAXIMUM_RANDOM_MATRIX_ORDINAL,
        "random_matrix_ordinal",
    )
    counter = _checked_prng_coordinate(element_index, typemax(UInt64), "element_index")
    return _bounded_normal_conversion(checked_key) do attempt
        parameter_normal_address(
            random_matrix_ordinal = ordinal,
            element_index = counter,
            sampler_attempt = attempt,
        )
    end
end

"""
One random matrix's checked PRNG-001 normal coordinates, admitted once for all its elements.

Each element's value equals `normal_conversion(key, random_matrix_ordinal, element_index)`
bit for bit: the same Philox words, attempt order and binary32 math. Admission (strict-math
support, key, ordinal and stream range) runs once per matrix instead of once per element.
"""
struct _MatrixNormalSampler
    key_words::Tuple{UInt32,UInt32}
    first_stream_id::UInt64

    function _MatrixNormalSampler(; key, random_matrix_ordinal)
        _require_strict_normal_math()
        checked_key = _checked_random_u64(key, "key")
        # The last of the 256 attempts lies on stream first + 127; the address check refuses an
        # ordinal whose final stream leaves the registered normal range.
        last_address = parameter_normal_address(
            random_matrix_ordinal = random_matrix_ordinal,
            element_index = 0,
            sampler_attempt = _MAXIMUM_SAMPLER_ATTEMPTS - UInt64(1),
        )
        first_stream_id = last_address.stream_id - (_NORMAL_STREAMS_PER_MATRIX - UInt64(1))
        key_words = (UInt32(checked_key & typemax(UInt32)), UInt32(checked_key >> 32))
        return new(key_words, first_stream_id)
    end
end

"""
Return the exact binary32 normal of one zero-based element of the sampler's matrix.

PRNG-001: attempts 2j and 2j + 1 read lanes (0, 1) and then (2, 3) of the one Philox block at
counter element_index, stream first_stream_id + j. The block is generated once per stream here,
where `_bounded_normal_conversion` regenerates it for each word; the words are the same.
"""
function (sampler::_MatrixNormalSampler)(element_index::UInt64)
    counter_low = UInt32(element_index & typemax(UInt32))
    counter_high = UInt32(element_index >> 32)
    for stream_offset = UInt64(0):(_NORMAL_STREAMS_PER_MATRIX-UInt64(1))
        stream_id = sampler.first_stream_id + stream_offset
        block = philox4x32_10(
            (
                counter_low,
                counter_high,
                UInt32(stream_id & typemax(UInt32)),
                UInt32(stream_id >> 32),
            ),
            sampler.key_words,
        )
        first_pair = _convert_normal_word_pair(block[1], block[2])
        first_pair === nothing || return first_pair
        second_pair = _convert_normal_word_pair(block[3], block[4])
        second_pair === nothing || return second_pair
    end
    throw(NormalSamplerWindowExhausted())
end
