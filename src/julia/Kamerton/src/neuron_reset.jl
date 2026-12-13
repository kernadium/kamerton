const _RESET_ADDRESS_STREAM_MAXIMUM = UInt64(0x4ffffffd2d8cbc7f)
const _RESET_RANDOM_MATRIX_ORDINAL_MAXIMUM = UInt64(300_000_000)
const _RESET_RANDOM_MATRIX_ORDINAL_RADIX = UInt64(300_000_002)
const _NEURON_RESET_GENERATION_MAXIMUM = UInt64(30_023_997)
const _RESET_BLOCK_COUNTER_MAXIMUM = UInt64(4_611_686_014_132_420_608)

function _checked_neuron_reset_coordinates(
    neuron_reset_generation,
    random_matrix_ordinal,
    element_index,
)
    generation = _checked_prng_coordinate(
        neuron_reset_generation,
        _NEURON_RESET_GENERATION_MAXIMUM,
        "neuron_reset_generation";
        minimum = UInt64(1),
    )
    ordinal = _checked_prng_coordinate(
        random_matrix_ordinal,
        _RESET_RANDOM_MATRIX_ORDINAL_MAXIMUM,
        "random_matrix_ordinal";
        minimum = UInt64(1),
    )
    counter = _checked_prng_coordinate(
        element_index,
        _RESET_BLOCK_COUNTER_MAXIMUM,
        "element_index",
    )
    return generation, ordinal, counter
end

"""Derive one checked PRNG-001 explicit-neuron-reset normal address."""
function neuron_reset_normal_address(;
    neuron_reset_generation,
    random_matrix_ordinal,
    element_index,
    sampler_attempt,
)
    generation, ordinal, counter = _checked_neuron_reset_coordinates(
        neuron_reset_generation,
        random_matrix_ordinal,
        element_index,
    )
    attempt = _checked_prng_coordinate(
        sampler_attempt,
        _MAXIMUM_SAMPLER_ATTEMPTS - 1,
        "sampler_attempt",
    )
    generation_ordinal =
        (generation - UInt64(1)) * _RESET_RANDOM_MATRIX_ORDINAL_RADIX + ordinal
    stream_id =
        _RESET_STREAM_BASE +
        generation_ordinal * _NORMAL_STREAMS_PER_MATRIX +
        attempt ÷ UInt64(2)
    stream_id <= _RESET_ADDRESS_STREAM_MAXIMUM || throw(
        RandomInputError("neuron-reset stream mapping is outside its registered range"),
    )
    first_lane = UInt8(2 * (attempt % UInt64(2)))
    return NormalAddress(stream_id, counter, first_lane, first_lane + UInt8(1))
end

function _neuron_reset_normal_conversion(;
    key,
    neuron_reset_generation,
    random_matrix_ordinal,
    element_index,
)
    _require_strict_normal_math()
    checked_key = _checked_random_u64(key, "key")
    generation, ordinal, counter = _checked_neuron_reset_coordinates(
        neuron_reset_generation,
        random_matrix_ordinal,
        element_index,
    )
    return _bounded_normal_conversion(checked_key) do attempt
        neuron_reset_normal_address(
            neuron_reset_generation = generation,
            random_matrix_ordinal = ordinal,
            element_index = counter,
            sampler_attempt = attempt,
        )
    end
end
