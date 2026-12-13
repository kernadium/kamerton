const _NORMAL_STREAMS_PER_MATRIX = UInt64(128)
const _MAXIMUM_RANDOM_MATRIX_ORDINAL = UInt64(300_000_001)
const _MAXIMUM_SAMPLER_ATTEMPTS = UInt64(256)

"""One immutable lane-paired PRNG-001 normal-conversion coordinate."""
struct NormalAddress
    stream_id::UInt64
    block_counter::UInt64
    first_lane::UInt8
    second_lane::UInt8
end

function _checked_prng_coordinate(
    value,
    maximum::UInt64,
    role::String;
    minimum::UInt64 = UInt64(0),
)
    value isa Integer && !(value isa Bool) && value >= 0 ||
        throw(RandomInputError("$role must be an exact unsigned integer"))
    wide_value = big(value)
    minimum <= wide_value <= maximum ||
        throw(RandomInputError("$role is outside its registered domain"))
    return UInt64(wide_value)
end

"""Derive the frozen 128-stream, two-attempt-per-stream normal address."""
function parameter_normal_address(; random_matrix_ordinal, element_index, sampler_attempt)
    ordinal = _checked_prng_coordinate(
        random_matrix_ordinal,
        _MAXIMUM_RANDOM_MATRIX_ORDINAL,
        "random_matrix_ordinal",
    )
    counter = _checked_prng_coordinate(element_index, typemax(UInt64), "element_index")
    attempt = _checked_prng_coordinate(
        sampler_attempt,
        _MAXIMUM_SAMPLER_ATTEMPTS - 1,
        "sampler_attempt",
    )
    stream_id = _NORMAL_STREAM_BASE + ordinal * _NORMAL_STREAMS_PER_MATRIX + attempt ÷ 2
    stream_id <= _NORMAL_STREAM_MAXIMUM ||
        throw(RandomInputError("normal stream mapping is outside its registered range"))
    first_lane = UInt8(2 * (attempt % 2))
    return NormalAddress(stream_id, counter, first_lane, first_lane + UInt8(1))
end
