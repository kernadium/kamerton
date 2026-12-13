//! PRNG-001 explicit neuron reset addresses; the seed and owning matrix index never change.

use crate::{NormalMath, RandomInputError, convert_normal_word_pair};

mod address;
pub(crate) use address::NeuronResetAddress;

#[cfg(test)]
#[path = "neuron_reset/tests.rs"]
mod when_neuron_reset_addresses_are_derived_tests;

/// Derives one checked address in the complete explicit-neuron-reset stream domain.
///
/// The caller maps authenticated GRAPH-001 roles and selected coordinates to their unchanged
/// row-major matrix element index. Generation is the authenticated prior per-slice count plus one.
///
/// # Errors
///
/// Refuses coordinates outside the complete PRNG-001 domain before sampling or allocation.
pub fn neuron_reset_address(
    random_matrix_ordinal: u64,
    neuron_reset_generation: u32,
    element_index: u64,
    sampler_attempt: u32,
) -> Result<NeuronResetAddress, RandomInputError> {
    if !(1..=300_000_000).contains(&random_matrix_ordinal) {
        return Err(RandomInputError::RandomMatrixOrdinalOutOfRange);
    }
    if !(1..=30_023_997).contains(&neuron_reset_generation)
        || element_index > 4_611_686_014_132_420_608
    {
        return Err(RandomInputError::NeuronResetCoordinateOutOfRange);
    }
    if sampler_attempt >= 256 {
        return Err(RandomInputError::SamplerAttemptOutOfRange);
    }
    let stream = u64::from(neuron_reset_generation - 1)
        .checked_mul(300_000_002)
        .and_then(|value| value.checked_add(random_matrix_ordinal))
        .and_then(|value| value.checked_mul(128))
        .and_then(|value| value.checked_add(u64::from(sampler_attempt / 2)))
        .and_then(|value| value.checked_add(0x4000_0000_0000_0000))
        .filter(|value| *value <= 0x4FFF_FFFD_2D8C_BCFF)
        .ok_or(RandomInputError::NormalAddressArithmeticOverflow)?;
    Ok(NeuronResetAddress::from_stream(
        stream,
        element_index,
        sampler_attempt,
    ))
}

/// Samples one scalar at the explicit PRNG-001 neuron reset coordinate.
/// Callers retain matrix-role selection, traversal, cohort mapping and scaling.
///
/// # Errors
/// Refuses out-of-domain coordinates, strict-math failures or finite-window exhaustion.
pub fn indexed_neuron_reset_normal<Math: NormalMath + ?Sized>(
    seed: u64,
    random_matrix_ordinal: u64,
    neuron_reset_generation: u32,
    row_major_element: u64,
    normal_math: &mut Math,
) -> Result<f32, RandomInputError> {
    for attempt in 0..256 {
        let address = neuron_reset_address(
            random_matrix_ordinal,
            neuron_reset_generation,
            row_major_element,
            attempt,
        )?;
        let words =
            crate::philox::words_at_coordinates(address.stream_id(), seed, address.block_counter());
        if let Some(value) = convert_normal_word_pair(
            words[usize::from(address.first_lane())],
            words[usize::from(address.second_lane())],
            normal_math,
        )? {
            return Ok(value);
        }
    }
    Err(RandomInputError::NormalSamplerWindowExhausted)
}
