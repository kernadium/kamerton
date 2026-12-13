//! CubeCL PRNG-001 explicit-neuron-reset stream address derivation.

use kamerton_determinism::{
    NEURON_RESET_STREAM_BASE, NEURON_RESET_STREAM_MAXIMUM, RandomInputError,
};

const NORMAL_STREAMS_PER_MATRIX: u64 = 128;
const MAXIMUM_ATTEMPT_COUNT: u32 = 256;
/// PRNG-001 `explicit_neuron_reset.address.random_matrix_ordinal_radix`.
const NEURON_RESET_ORDINAL_RADIX: u64 = 300_000_002;
/// The largest random matrix ordinal a reset block matrix can have.
const MAXIMUM_NEURON_RESET_ORDINAL: u64 = 300_000_000;
/// PRNG-001 `explicit_neuron_reset.generation.maximum`.
const MAXIMUM_NEURON_RESET_GENERATION: u32 = 30_023_997;
/// PRNG-001 `explicit_neuron_reset.limits.maximum_block_counter_decimal`.
const MAXIMUM_NEURON_RESET_ELEMENT: u64 = 4_611_686_014_132_420_608;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct NormalAddress {
    pub(super) stream_id: u64,
    pub(super) block_counter: u64,
    pub(super) first_lane: u8,
    pub(super) second_lane: u8,
}

/// PRNG-001 `explicit_neuron_reset.address`: the stream is
/// `0x4000000000000000 + (((generation - 1) * 300000002 + ordinal) * 128 + floor(attempt / 2))`
/// and the block counter is the element's unchanged row-major index in its owning matrix.
pub(super) fn neuron_reset_address(
    random_matrix_ordinal: u64,
    neuron_reset_generation: u32,
    element_index: u64,
    sampler_attempt: u32,
) -> Result<NormalAddress, RandomInputError> {
    if !(1..=MAXIMUM_NEURON_RESET_ORDINAL).contains(&random_matrix_ordinal) {
        return Err(RandomInputError::RandomMatrixOrdinalOutOfRange);
    }
    if !(1..=MAXIMUM_NEURON_RESET_GENERATION).contains(&neuron_reset_generation) {
        return Err(RandomInputError::NormalStreamOutOfRange);
    }
    if element_index > MAXIMUM_NEURON_RESET_ELEMENT {
        return Err(RandomInputError::NormalAddressArithmeticOverflow);
    }
    if sampler_attempt >= MAXIMUM_ATTEMPT_COUNT {
        return Err(RandomInputError::SamplerAttemptOutOfRange);
    }
    let stream_id = u64::from(neuron_reset_generation - 1)
        .checked_mul(NEURON_RESET_ORDINAL_RADIX)
        .and_then(|value| value.checked_add(random_matrix_ordinal))
        .and_then(|value| value.checked_mul(NORMAL_STREAMS_PER_MATRIX))
        .and_then(|value| value.checked_add(u64::from(sampler_attempt / 2)))
        .and_then(|value| value.checked_add(NEURON_RESET_STREAM_BASE))
        .ok_or(RandomInputError::NormalAddressArithmeticOverflow)?;
    if stream_id > NEURON_RESET_STREAM_MAXIMUM {
        return Err(RandomInputError::NormalStreamOutOfRange);
    }
    let first_lane = if sampler_attempt.is_multiple_of(2) {
        0
    } else {
        2
    };
    Ok(NormalAddress {
        stream_id,
        block_counter: element_index,
        first_lane,
        second_lane: first_lane + 1,
    })
}
