"""Closed stateless PRNG facade over the backend-free Philox leaf."""

from std.collections import List

from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.permutation import (
    _high_word,
    _low_word,
    _philox4x32_10,
    _PhiloxBlock,
)


comptime _PARAMETER_UNIFORM_FIRST = UInt64(0x1000000000000000)
comptime _PARAMETER_UNIFORM_LAST = UInt64(0x1000000011E1A301)
comptime _NORMAL_FIRST = UInt64(0x1800000000000000)
comptime _NORMAL_LAST = UInt64(0x18000008F0D180FF)
comptime _INPUT_FIRST = UInt64(0x2000000000000000)
comptime _TARGET_FIRST = UInt64(0x3000000000000000)
comptime _NEURON_RESET_FIRST = UInt64(0x4000000000000000)
comptime _NEURON_RESET_LAST = UInt64(0x4FFFFFFD2D8CBCFF)
comptime _CASE_FIRST = UInt64(0x5000000000000000)
comptime _CASE_LAST = UInt64(0x5000000000000006)


def _is_registered_stream_id(stream_id: UInt64) -> Bool:
    if (
        stream_id >= _PARAMETER_UNIFORM_FIRST
        and stream_id <= _PARAMETER_UNIFORM_LAST
    ):
        return True
    if stream_id >= _NORMAL_FIRST and stream_id <= _NORMAL_LAST:
        return True
    if stream_id >= _INPUT_FIRST and stream_id <= _INPUT_FIRST + 6:
        var offset = stream_id - _INPUT_FIRST
        return offset == 0 or offset == 3 or offset == 4 or offset == 6
    if stream_id >= _TARGET_FIRST and stream_id <= _TARGET_FIRST + 6:
        var offset = stream_id - _TARGET_FIRST
        return (
            offset == 0
            or offset == 1
            or offset == 3
            or offset == 4
            or offset == 6
        )
    if stream_id >= _NEURON_RESET_FIRST and stream_id <= _NEURON_RESET_LAST:
        return True
    return stream_id >= _CASE_FIRST and stream_id <= _CASE_LAST


def _require_registered_stream_id(
    stream_id: UInt64,
) raises RandomInputError:
    if not _is_registered_stream_id(stream_id):
        raise RandomInputError.unassigned_stream_id


struct WordOffset(ImplicitlyCopyable):
    """One checked unsigned-66 word address split into block and lane."""

    var _block_counter: UInt64
    var _lane: UInt8

    def __init__(
        out self, block_counter: UInt64, lane: UInt8
    ) raises RandomInputError:
        if lane > 3:
            raise RandomInputError.lane_out_of_range
        self._block_counter = block_counter
        self._lane = lane

    @staticmethod
    def from_canonical_decimal(
        value: String,
    ) raises RandomInputError -> Self:
        """Parse an exact decimal value in the closed unsigned-66 range."""
        var source = value.as_bytes()
        if len(source) == 0 or (
            len(source) > 1 and source[0] == UInt8(ord("0"))
        ):
            raise RandomInputError.word_offset_out_of_range
        var block_counter = UInt64(0)
        var lane = UInt8(0)
        for character in source:
            if character < UInt8(ord("0")) or character > UInt8(ord("9")):
                raise RandomInputError.word_offset_out_of_range
            var product = UInt16(lane) * UInt16(10) + UInt16(
                character - UInt8(ord("0"))
            )
            var carry = UInt64(product // UInt16(4))
            if block_counter > (UInt64.MAX - carry) // UInt64(10):
                raise RandomInputError.word_offset_out_of_range
            block_counter = block_counter * UInt64(10) + carry
            lane = UInt8(product % UInt16(4))
        return Self(block_counter, lane)

    def _reauthenticated_parts(
        self,
    ) raises RandomInputError -> Tuple[UInt64, UInt8]:
        if self._lane > 3:
            raise RandomInputError.lane_out_of_range
        return (self._block_counter, self._lane)


struct RandomStream(ImplicitlyCopyable):
    """One closed, immutable Philox key and numeric stream assignment."""

    var _key: UInt64
    var _stream_id: UInt64

    def __init__(
        out self, key: UInt64, stream_id: UInt64
    ) raises RandomInputError:
        _require_registered_stream_id(stream_id)
        self._key = key
        self._stream_id = stream_id

    def _reauthenticated_parts(
        self,
    ) raises RandomInputError -> Tuple[UInt64, UInt64]:
        _require_registered_stream_id(self._stream_id)
        return (self._key, self._stream_id)


def construct_stream(
    key: UInt64, stream_id: UInt64
) raises RandomInputError -> RandomStream:
    """Construct a stream only from a registered numeric domain."""
    return RandomStream(key, stream_id)


def _word_at(
    key: UInt64, stream_id: UInt64, block_counter: UInt64, lane: UInt8
) -> UInt32:
    var counter = _PhiloxBlock(
        _low_word(block_counter),
        _high_word(block_counter),
        _low_word(stream_id),
        _high_word(stream_id),
    )
    return _philox4x32_10(counter, _low_word(key), _high_word(key))._word(lane)


def _generate_validated_words(
    key: UInt64,
    stream_id: UInt64,
    block_counter: UInt64,
    lane: UInt8,
    word_count: UInt64,
) raises -> List[UInt32]:
    var current_block_counter = block_counter
    var current_lane = lane
    var result = List[UInt32](capacity=Int(word_count))
    for index in range(Int(word_count)):
        result.append(
            _word_at(key, stream_id, current_block_counter, current_lane)
        )
        if index + 1 < Int(word_count):
            if current_lane == 3:
                current_lane = 0
                current_block_counter += 1
            else:
                current_lane += 1
    return result^


def generate_words(
    stream: RandomStream, start: WordOffset, word_count: UInt64
) raises RandomInputError -> List[UInt32]:
    """Generate after the complete unsigned-66 address is admitted."""
    var stream_parts = stream._reauthenticated_parts()
    var offset_parts = start._reauthenticated_parts()
    var block_counter = offset_parts[0]
    var lane = offset_parts[1]
    if word_count > 0:
        var additional_words = word_count - 1
        var advance = additional_words // UInt64(4)
        var lane_sum = UInt64(lane) + additional_words % UInt64(4)
        advance += lane_sum // UInt64(4)
        if block_counter > UInt64.MAX - advance:
            raise RandomInputError.word_range_out_of_range
    if word_count > UInt64(Int.MAX):
        raise RandomInputError.output_length_overflow
    try:
        return _generate_validated_words(
            stream_parts[0],
            stream_parts[1],
            block_counter,
            lane,
            word_count,
        )
    except _:
        raise RandomInputError.output_allocation_failed


def uniform_fraction(word: UInt32) -> Float32:
    """Apply the PRNG-001 full24 conversion into `[0, 1)`."""
    return Float32(word >> UInt32(8)) * Float32(5.9604644775390625e-8)
