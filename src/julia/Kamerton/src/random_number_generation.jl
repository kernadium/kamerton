const _PHILOX_MULTIPLIER_ZERO = UInt32(0xd2511f53)
const _PHILOX_MULTIPLIER_ONE = UInt32(0xcd9e8d57)
const _PHILOX_KEY_INCREMENT_ZERO = UInt32(0x9e3779b9)
const _PHILOX_KEY_INCREMENT_ONE = UInt32(0xbb67ae85)
const _WORD_OFFSET_MAXIMUM = (UInt128(1) << 66) - 1
const _UNIFORM_SCALE = reinterpret(Float32, UInt32(0x33800000))

function _checked_word(value, role::String)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(UInt32) ||
        throw(RandomInputError("$role must be an unsigned 32-bit integer"))
    return UInt32(value)
end

function _checked_random_u64(value, role::String)
    value isa Integer && !(value isa Bool) && 0 <= value <= typemax(UInt64) ||
        throw(RandomInputError("$role must be an unsigned 64-bit integer"))
    return UInt64(value)
end

function _multiply_high_low(left::UInt32, right::UInt32)
    product = UInt64(left) * UInt64(right)
    return UInt32(product >> 32), UInt32(product & typemax(UInt32))
end

function philox4x32_10(counter::Tuple, key::Tuple)
    length(counter) == 4 || throw(RandomInputError("counter must contain four words"))
    length(key) == 2 || throw(RandomInputError("key must contain two words"))
    counter_zero, counter_one, counter_two, counter_three =
        map(value -> _checked_word(value, "counter word"), counter)
    key_zero, key_one = map(value -> _checked_word(value, "key word"), key)
    for round_number = 1:10
        product_zero_high, product_zero_low =
            _multiply_high_low(_PHILOX_MULTIPLIER_ZERO, counter_zero)
        product_one_high, product_one_low =
            _multiply_high_low(_PHILOX_MULTIPLIER_ONE, counter_two)
        counter_zero, counter_one, counter_two, counter_three = (
            xor(product_one_high, counter_one, key_zero),
            product_one_low,
            xor(product_zero_high, counter_three, key_one),
            product_zero_low,
        )
        if round_number < 10
            key_zero += _PHILOX_KEY_INCREMENT_ZERO
            key_one += _PHILOX_KEY_INCREMENT_ONE
        end
    end
    return (counter_zero, counter_one, counter_two, counter_three)
end

philox4x32_10(::Any, ::Any) =
    throw(RandomInputError("counter and key must be immutable word tuples"))

struct RandomStream
    seed::UInt64
    stream_id::UInt64

    function RandomStream(seed::UInt64, stream_id::UInt64)
        _registered_stream_id(stream_id) ||
            throw(RandomInputError("stream_id is not a registered stream identity"))
        new(seed, stream_id)
    end
end

RandomStream(seed, stream_id) = RandomStream(
    _checked_random_u64(seed, "seed"),
    _checked_random_u64(stream_id, "stream_id"),
)

const _PARAMETER_STREAM_BASE = UInt64(0x1000000000000000)
const _PARAMETER_STREAM_MAXIMUM = _PARAMETER_STREAM_BASE + 300_000_001
const _NORMAL_STREAM_BASE = UInt64(0x1800000000000000)
const _NORMAL_STREAM_MAXIMUM = UInt64(0x18000008f0d180ff)
const _INPUT_STREAM_BASE = UInt64(0x2000000000000000)
const _INPUT_STREAMS = Set(_INPUT_STREAM_BASE + ordinal for ordinal in (0, 3, 4, 6))
const _TARGET_STREAM_BASE = UInt64(0x3000000000000000)
const _TARGET_STREAMS = Set(_TARGET_STREAM_BASE + ordinal for ordinal in (0, 1, 3, 4, 6))
const _RESET_STREAM_BASE = UInt64(0x4000000000000000)
const _RESET_STREAM_MAXIMUM = UInt64(0x4ffffffd2d8cbcff)
const _CASE_STREAM_BASE = UInt64(0x5000000000000000)
const _CASE_STREAMS = Set(_CASE_STREAM_BASE + ordinal for ordinal = 0:6)

function _registered_stream_id(stream_id::UInt64)
    return _PARAMETER_STREAM_BASE <= stream_id <= _PARAMETER_STREAM_MAXIMUM ||
           _NORMAL_STREAM_BASE <= stream_id <= _NORMAL_STREAM_MAXIMUM ||
           stream_id in _INPUT_STREAMS ||
           stream_id in _TARGET_STREAMS ||
           _RESET_STREAM_BASE <= stream_id <= _RESET_STREAM_MAXIMUM ||
           stream_id in _CASE_STREAMS
end

function construct_stream(; stream_id, seed)
    checked_stream_id = _checked_random_u64(stream_id, "stream_id")
    checked_seed = _checked_random_u64(seed, "seed")
    return RandomStream(checked_seed, checked_stream_id)
end

function decode_word_offset(word_offset)
    word_offset isa Integer && !(word_offset isa Bool) ||
        throw(RandomInputError("word_offset must be an unsigned 66-bit integer"))
    0 <= word_offset <= _WORD_OFFSET_MAXIMUM ||
        throw(RandomInputError("word_offset is out of range"))
    block_counter, lane = divrem(UInt128(word_offset), UInt128(4))
    return UInt64(block_counter), UInt8(lane)
end

function philox_word_at(key, stream_id, block_counter, lane)
    checked_key = _checked_random_u64(key, "key")
    checked_stream_id = _checked_random_u64(stream_id, "stream_id")
    _registered_stream_id(checked_stream_id) ||
        throw(RandomInputError("stream_id is not a registered stream identity"))
    checked_block_counter = _checked_random_u64(block_counter, "block_counter")
    lane isa Integer && !(lane isa Bool) && 0 <= lane <= 3 ||
        throw(RandomInputError("lane must be an unsigned integer in [0,3]"))
    return _philox_word_at(
        checked_key,
        checked_stream_id,
        checked_block_counter,
        UInt8(lane),
    )
end

function _philox_word_at(key::UInt64, stream_id::UInt64, block_counter::UInt64, lane::UInt8)
    block = philox4x32_10(
        (
            UInt32(block_counter & typemax(UInt32)),
            UInt32(block_counter >> 32),
            UInt32(stream_id & typemax(UInt32)),
            UInt32(stream_id >> 32),
        ),
        (UInt32(key & typemax(UInt32)), UInt32(key >> 32)),
    )
    return block[Int(lane)+1]
end

function _validate_word_range(word_offset, word_count)
    wide_offset = _checked_word_range_offset(word_offset)
    word_count isa Integer && !(word_count isa Bool) && word_count >= 0 ||
        throw(RandomInputError("word_count must be an unsigned integer"))
    wide_count = big(word_count)
    wide_count == 0 ||
        wide_count - 1 <= big(_WORD_OFFSET_MAXIMUM) - wide_offset ||
        throw(RandomInputError("word range is out of range"))
    wide_count <= typemax(Int) ÷ sizeof(UInt32) ||
        throw(RandomInputError("word_count exceeds local resources"))
    return UInt128(wide_offset), Int(wide_count)
end

function generate_words(stream::RandomStream; word_offset, word_count)
    offset, output_length = _validate_word_range(word_offset, word_count)
    words = Vector{UInt32}(undef, output_length)
    for destination_index in eachindex(words)
        relative_index = UInt128(destination_index - 1)
        block_counter, lane = decode_word_offset(offset + relative_index)
        words[destination_index] =
            _philox_word_at(stream.seed, stream.stream_id, block_counter, lane)
    end
    return words
end

generate_words(::Any; word_offset, word_count) =
    throw(RandomInputError("word generation requires an authenticated RandomStream"))

function uniform_fraction(word)
    checked_word = _checked_word(word, "word")
    integer_fraction = checked_word >> 8
    return Float32(integer_fraction) * _UNIFORM_SCALE
end

function _checked_word_range_offset(word_offset)
    word_offset isa Integer && !(word_offset isa Bool) && word_offset >= 0 ||
        throw(RandomInputError("word_offset must be an unsigned integer"))
    wide_offset = big(word_offset)
    wide_offset <= _WORD_OFFSET_MAXIMUM ||
        throw(RandomInputError("word_offset is out of range"))
    return wide_offset
end
