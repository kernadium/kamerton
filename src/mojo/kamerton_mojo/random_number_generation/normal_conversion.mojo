"""Finite indexed Marsaglia conversion over the PRNG-001 normal domain."""

from kamerton_mojo.random_number_generation.errors import RandomInputError
from kamerton_mojo.random_number_generation.philox import (
    _word_at,
    uniform_fraction,
)
from kamerton_mojo.random_number_generation.strict_scalar_math import (
    _StrictNormalMath,
)


comptime _NORMAL_STREAM_BASE = UInt64(0x1800000000000000)
comptime _NORMAL_STREAM_MAXIMUM = UInt64(0x18000008F0D180FF)
comptime _NORMAL_STREAMS_PER_MATRIX = UInt64(128)
comptime _MAXIMUM_RANDOM_MATRIX_ORDINAL = UInt64(300000001)
comptime _MAXIMUM_ATTEMPT_COUNT = UInt32(256)
comptime _NEURON_RESET_STREAM_BASE = UInt64(0x4000000000000000)
comptime _NEURON_RESET_STREAM_MAXIMUM = UInt64(0x4FFFFFFD2D8CBC7F)
comptime _NEURON_RESET_RANDOM_MATRIX_RADIX = UInt64(300000002)
comptime _NEURON_RESET_MAXIMUM_RANDOM_MATRIX_ORDINAL = UInt64(300000000)
comptime _NEURON_RESET_MAXIMUM_BLOCK_COUNTER = UInt64(4611686014132420608)
comptime _MAXIMUM_NEURON_RESET_GENERATION = UInt32(30023997)


@fieldwise_init
struct _NormalAddress(ImplicitlyCopyable):
    var stream_id: UInt64
    var block_counter: UInt64
    var first_lane: UInt8
    var second_lane: UInt8


def _normal_address(
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    sampler_attempt: UInt32,
) raises RandomInputError -> _NormalAddress:
    if random_matrix_ordinal > _MAXIMUM_RANDOM_MATRIX_ORDINAL:
        raise RandomInputError.random_matrix_ordinal_out_of_range
    if sampler_attempt >= _MAXIMUM_ATTEMPT_COUNT:
        raise RandomInputError.sampler_attempt_out_of_range
    if (
        random_matrix_ordinal
        > (UInt64.MAX - _NORMAL_STREAM_BASE) // _NORMAL_STREAMS_PER_MATRIX
    ):
        raise RandomInputError.normal_address_arithmetic_overflow
    var stream_id = (
        _NORMAL_STREAM_BASE
        + random_matrix_ordinal * _NORMAL_STREAMS_PER_MATRIX
        + UInt64(sampler_attempt // UInt32(2))
    )
    if stream_id > _NORMAL_STREAM_MAXIMUM:
        raise RandomInputError.normal_stream_out_of_range
    var first_lane = UInt8(0) if sampler_attempt % UInt32(2) == 0 else UInt8(2)
    return _NormalAddress(
        stream_id, element_index, first_lane, first_lane + UInt8(1)
    )


def _convert_word_pair(
    first_word: UInt32,
    second_word: UInt32,
    normal_math: _StrictNormalMath,
) raises RandomInputError -> Optional[Float32]:
    var first_uniform = uniform_fraction(first_word)
    var second_uniform = uniform_fraction(second_word)
    var first_coordinate = normal_math.subtract32(
        normal_math.multiply32(2, first_uniform), 1
    )
    var second_coordinate = normal_math.subtract32(
        normal_math.multiply32(2, second_uniform), 1
    )
    var first_squared = normal_math.multiply32(
        first_coordinate, first_coordinate
    )
    var second_squared = normal_math.multiply32(
        second_coordinate, second_coordinate
    )
    var radius_squared = normal_math.sum32(first_squared, second_squared)
    if radius_squared <= 0 or radius_squared >= 1:
        return Optional[Float32]()
    var logarithm = normal_math.log32(radius_squared)
    var numerator = normal_math.multiply32(-2, logarithm)
    var quotient = normal_math.divide32(numerator, radius_squared)
    var multiplier = normal_math.square_root32(quotient)
    return Optional[Float32](
        normal_math.multiply32(first_coordinate, multiplier)
    )


def _indexed_normal(
    key: UInt64,
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    normal_math: _StrictNormalMath,
) raises RandomInputError -> Float32:
    """Return the first accepted component in the exact finite address window."""

    _ = _normal_address(random_matrix_ordinal, element_index, 0)
    for sampler_attempt in range(Int(_MAXIMUM_ATTEMPT_COUNT)):
        var address = _normal_address(
            random_matrix_ordinal, element_index, UInt32(sampler_attempt)
        )
        var converted = _convert_word_pair(
            _word_at(
                key,
                address.stream_id,
                address.block_counter,
                address.first_lane,
            ),
            _word_at(
                key,
                address.stream_id,
                address.block_counter,
                address.second_lane,
            ),
            normal_math,
        )
        if converted:
            return converted.value()
    raise RandomInputError.normal_sampler_window_exhausted


def _require_neuron_reset_normal_domain(
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    neuron_reset_generation: UInt32,
    sampler_attempt: UInt32,
) raises RandomInputError:
    if (
        random_matrix_ordinal == 0
        or random_matrix_ordinal > _NEURON_RESET_MAXIMUM_RANDOM_MATRIX_ORDINAL
    ):
        raise RandomInputError.random_matrix_ordinal_out_of_range
    if element_index > _NEURON_RESET_MAXIMUM_BLOCK_COUNTER:
        raise RandomInputError.neuron_reset_block_counter_out_of_range
    if (
        neuron_reset_generation == 0
        or neuron_reset_generation > _MAXIMUM_NEURON_RESET_GENERATION
    ):
        raise RandomInputError.neuron_reset_generation_out_of_range
    if sampler_attempt >= _MAXIMUM_ATTEMPT_COUNT:
        raise RandomInputError.sampler_attempt_out_of_range


def _neuron_reset_normal_address(
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    neuron_reset_generation: UInt32,
    sampler_attempt: UInt32,
) raises RandomInputError -> _NormalAddress:
    """Derive one checked PRNG-001 explicit-neuron-reset word pair."""

    _require_neuron_reset_normal_domain(
        random_matrix_ordinal,
        element_index,
        neuron_reset_generation,
        sampler_attempt,
    )
    var generation_offset = UInt64(neuron_reset_generation - UInt32(1))
    if generation_offset > UInt64.MAX // _NEURON_RESET_RANDOM_MATRIX_RADIX:
        raise RandomInputError.normal_address_arithmetic_overflow
    var matrix_address = generation_offset * _NEURON_RESET_RANDOM_MATRIX_RADIX
    if matrix_address > UInt64.MAX - random_matrix_ordinal:
        raise RandomInputError.normal_address_arithmetic_overflow
    matrix_address += random_matrix_ordinal
    if matrix_address > UInt64.MAX // _NORMAL_STREAMS_PER_MATRIX:
        raise RandomInputError.normal_address_arithmetic_overflow
    var stream_offset = matrix_address * _NORMAL_STREAMS_PER_MATRIX
    var attempt_half = UInt64(sampler_attempt // UInt32(2))
    if stream_offset > UInt64.MAX - attempt_half:
        raise RandomInputError.normal_address_arithmetic_overflow
    stream_offset += attempt_half
    if _NEURON_RESET_STREAM_BASE > UInt64.MAX - stream_offset:
        raise RandomInputError.normal_address_arithmetic_overflow
    var stream_id = _NEURON_RESET_STREAM_BASE + stream_offset
    if stream_id > _NEURON_RESET_STREAM_MAXIMUM:
        raise RandomInputError.neuron_reset_stream_out_of_range
    var first_lane = UInt8(0) if sampler_attempt % UInt32(2) == 0 else UInt8(2)
    return _NormalAddress(
        stream_id, element_index, first_lane, first_lane + UInt8(1)
    )


def _indexed_neuron_reset_normal(
    key: UInt64,
    random_matrix_ordinal: UInt64,
    element_index: UInt64,
    neuron_reset_generation: UInt32,
    normal_math: _StrictNormalMath,
) raises RandomInputError -> Float32:
    """Use the existing bounded sampler at the explicit-neuron-reset address."""

    _ = _neuron_reset_normal_address(
        random_matrix_ordinal, element_index, neuron_reset_generation, 0
    )
    for sampler_attempt in range(Int(_MAXIMUM_ATTEMPT_COUNT)):
        var address = _neuron_reset_normal_address(
            random_matrix_ordinal,
            element_index,
            neuron_reset_generation,
            UInt32(sampler_attempt),
        )
        var converted = _convert_word_pair(
            _word_at(
                key,
                address.stream_id,
                address.block_counter,
                address.first_lane,
            ),
            _word_at(
                key,
                address.stream_id,
                address.block_counter,
                address.second_lane,
            ),
            normal_math,
        )
        if converted:
            return converted.value()
    raise RandomInputError.normal_sampler_window_exhausted
