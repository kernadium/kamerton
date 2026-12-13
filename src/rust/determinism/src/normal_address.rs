//! Checked addresses for the finite indexed PRNG-001 normal sampler.

use super::RandomInputError;

use crate::{NORMAL_STREAM_BASE, NORMAL_STREAM_MAXIMUM};
const NORMAL_STREAMS_PER_MATRIX: u64 = 128;
const MAXIMUM_RANDOM_MATRIX_ORDINAL: u64 = 300_000_001;
const MAXIMUM_ATTEMPT_COUNT: u32 = 256;

/// One collision-free Philox address for a paired normal-sampler attempt.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct NormalAddress {
    stream_id: u64,
    block_counter: u64,
    first_lane: u8,
    second_lane: u8,
}

impl NormalAddress {
    pub(crate) const fn from_stream(
        stream_id: u64,
        block_counter: u64,
        sampler_attempt: u32,
    ) -> Self {
        let first_lane = 2 * (sampler_attempt % 2) as u8;
        Self {
            stream_id,
            block_counter,
            first_lane,
            second_lane: first_lane + 1,
        }
    }

    /// Returns the registered normal-stream identity.
    #[must_use]
    pub const fn stream_id(self) -> u64 {
        self.stream_id
    }

    /// Returns the matrix element's Philox block counter.
    #[must_use]
    pub const fn block_counter(self) -> u64 {
        self.block_counter
    }

    /// Returns the first word lane for this paired attempt.
    #[must_use]
    pub const fn first_lane(self) -> u8 {
        self.first_lane
    }

    /// Returns the second word lane for this paired attempt.
    #[must_use]
    pub const fn second_lane(self) -> u8 {
        self.second_lane
    }
}

/// Derives the exact finite normal-sampler address for one matrix element and attempt.
///
/// # Errors
///
/// Returns [`RandomInputError`] when either coordinate is outside its frozen domain or when
/// checked address arithmetic cannot produce a stream in the assigned normal interval.
pub fn normal_address(
    random_matrix_ordinal: u64,
    element_index: u64,
    sampler_attempt: u32,
) -> Result<NormalAddress, RandomInputError> {
    if random_matrix_ordinal > MAXIMUM_RANDOM_MATRIX_ORDINAL {
        return Err(RandomInputError::RandomMatrixOrdinalOutOfRange);
    }
    if sampler_attempt >= MAXIMUM_ATTEMPT_COUNT {
        return Err(RandomInputError::SamplerAttemptOutOfRange);
    }

    let matrix_offset = random_matrix_ordinal
        .checked_mul(NORMAL_STREAMS_PER_MATRIX)
        .ok_or(RandomInputError::NormalAddressArithmeticOverflow)?;
    let attempt_pair = u64::from(sampler_attempt / 2);
    let stream_id = NORMAL_STREAM_BASE
        .checked_add(matrix_offset)
        .and_then(|value| value.checked_add(attempt_pair))
        .ok_or(RandomInputError::NormalAddressArithmeticOverflow)?;
    if stream_id > NORMAL_STREAM_MAXIMUM {
        return Err(RandomInputError::NormalStreamOutOfRange);
    }

    Ok(NormalAddress::from_stream(
        stream_id,
        element_index,
        sampler_attempt,
    ))
}

#[cfg(test)]
mod when_a_normal_address_is_derived {
    use rstest::rstest;

    use super::{RandomInputError, normal_address};

    #[rstest]
    #[case::first_parity(0, 0x1800_0000_0000_0380, 0, 1)]
    #[case::second_parity(1, 0x1800_0000_0000_0380, 2, 3)]
    #[case::next_stream(2, 0x1800_0000_0000_0381, 0, 1)]
    fn should_use_attempt_pair_and_lane_parity_when_address_is_derived(
        #[case] sampler_attempt: u32,
        #[case] expected_stream_id: u64,
        #[case] expected_first_lane: u8,
        #[case] expected_second_lane: u8,
    ) {
        // Given: a registered matrix ordinal, element index, and sampler attempt.

        // When: the finite normal address is derived.
        let observed = normal_address(7, 11, sampler_attempt);

        // Then: stream, counter, and paired lanes match the frozen address map.
        assert_eq!(
            observed.map(|address| (
                address.stream_id(),
                address.block_counter(),
                address.first_lane(),
                address.second_lane(),
            )),
            Ok((
                expected_stream_id,
                11,
                expected_first_lane,
                expected_second_lane,
            ))
        );
    }

    #[test]
    fn should_map_last_registered_coordinate_when_maximum_address_is_derived() {
        // Given: the maximum matrix, element, and attempt coordinate.

        // When: the boundary address is derived.
        let observed = normal_address(300_000_001, u64::MAX, 255);

        // Then: the coordinate maps to the final assigned stream and lane pair.
        assert_eq!(
            observed.map(|address| (
                address.stream_id(),
                address.block_counter(),
                address.first_lane(),
                address.second_lane(),
            )),
            Ok((0x1800_0008_F0D1_80FF, u64::MAX, 2, 3))
        );
    }

    #[rstest]
    #[case::matrix_after_maximum(300_000_002, 0, RandomInputError::RandomMatrixOrdinalOutOfRange)]
    #[case::attempt_after_window(0, 256, RandomInputError::SamplerAttemptOutOfRange)]
    fn should_refuse_coordinate_when_address_is_outside_domain(
        #[case] random_matrix_ordinal: u64,
        #[case] sampler_attempt: u32,
        #[case] expected: RandomInputError,
    ) {
        // Given: a matrix ordinal or sampler attempt immediately outside its domain.

        // When: address derivation validates the complete coordinate.
        let observed = normal_address(random_matrix_ordinal, 0, sampler_attempt);

        // Then: derivation returns the exact typed refusal.
        assert_eq!(observed, Err(expected));
    }
}
