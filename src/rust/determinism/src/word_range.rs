//! Checked PRNG-001 / SCEN-001 Philox word-range scheduling over shared value primitives.

use crate::{
    CASE_GENERATION_STREAM_BASE, CASE_GENERATION_STREAM_MAXIMUM, INPUT_STREAMS,
    NEURON_RESET_STREAM_BASE, NEURON_RESET_STREAM_MAXIMUM, NORMAL_STREAM_BASE,
    NORMAL_STREAM_MAXIMUM, PARAMETER_UNIFORM_STREAM_BASE, PARAMETER_UNIFORM_STREAM_MAXIMUM,
    RandomInputError, TARGET_STREAMS, words_at_coordinates,
};

const WORD_OFFSET_MAXIMUM: u128 = (1_u128 << 66) - 1;

/// One validated seed and immutable registered numeric stream identity.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RandomStream {
    seed: u64,
    stream_id: u64,
}

impl RandomStream {
    /// Returns the exact root seed.
    #[must_use]
    pub const fn seed(self) -> u64 {
        self.seed
    }

    /// Returns the exact registered numeric stream identity.
    #[must_use]
    pub const fn stream_id(self) -> u64 {
        self.stream_id
    }
}

/// Constructs an immutable stream only for an identity assigned by PRNG-001 or SCEN-001.
///
/// # Errors
///
/// Returns [`RandomInputError::UnassignedStreamId`] when `stream_id` is outside the closed
/// numeric registry.
pub const fn construct_stream(stream_id: u64, seed: u64) -> Result<RandomStream, RandomInputError> {
    if is_registered_stream_id(stream_id) {
        Ok(RandomStream { seed, stream_id })
    } else {
        Err(RandomInputError::UnassignedStreamId { stream_id })
    }
}

/// Decodes a checked 66-bit word offset into its `u64` Philox block counter and lane.
///
/// # Errors
///
/// Returns [`RandomInputError::WordOffsetOutOfRange`] when `word_offset` exceeds 66 bits.
pub fn decode_word_offset(word_offset: u128) -> Result<(u64, u8), RandomInputError> {
    if word_offset > WORD_OFFSET_MAXIMUM {
        return Err(RandomInputError::WordOffsetOutOfRange);
    }
    let block_counter =
        u64::try_from(word_offset >> 2).map_err(|_| RandomInputError::WordOffsetOutOfRange)?;
    let lane = u8::try_from(word_offset & 3).map_err(|_| RandomInputError::WordOffsetOutOfRange)?;
    Ok((block_counter, lane))
}

/// Returns one exact word from a checked registered stream, block counter, and lane tuple.
///
/// # Errors
///
/// Returns [`RandomInputError::LaneOutOfRange`] when `lane` is greater than three.
pub fn philox_word_at(
    stream: &RandomStream,
    block_counter: u64,
    lane: u8,
) -> Result<u32, RandomInputError> {
    if lane > 3 {
        return Err(RandomInputError::LaneOutOfRange { lane });
    }
    Ok(words_at_coordinates(stream.stream_id, stream.seed, block_counter)[usize::from(lane)])
}

/// Generates a fresh host vector for one checked PRNG-001 word range.
///
/// # Errors
///
/// Returns [`RandomInputError`] before allocation when range arithmetic, the 66-bit address
/// domain, or target-native vector extent is invalid, or when complete reservation fails.
pub fn generate_words(
    stream: &RandomStream,
    word_offset: u128,
    word_count: u128,
) -> Result<Vec<u32>, RandomInputError> {
    let range_end = validate_word_range(word_offset, word_count)?;
    let output_length =
        usize::try_from(word_count).map_err(|_| RandomInputError::OutputLengthOverflow)?;
    let mut output = Vec::new();
    output
        .try_reserve_exact(output_length)
        .map_err(|_| RandomInputError::OutputAllocationFailed)?;

    for absolute_offset in word_offset..range_end {
        let (block_counter, lane) = decode_word_offset(absolute_offset)?;
        output.push(philox_word_at(stream, block_counter, lane)?);
    }
    Ok(output)
}

const fn is_registered_stream_id(stream_id: u64) -> bool {
    is_in_range(
        stream_id,
        PARAMETER_UNIFORM_STREAM_BASE,
        PARAMETER_UNIFORM_STREAM_MAXIMUM,
    ) || is_in_range(stream_id, NORMAL_STREAM_BASE, NORMAL_STREAM_MAXIMUM)
        || contains_stream(&INPUT_STREAMS, stream_id)
        || contains_stream(&TARGET_STREAMS, stream_id)
        || is_in_range(
            stream_id,
            NEURON_RESET_STREAM_BASE,
            NEURON_RESET_STREAM_MAXIMUM,
        )
        || is_in_range(
            stream_id,
            CASE_GENERATION_STREAM_BASE,
            CASE_GENERATION_STREAM_MAXIMUM,
        )
}

const fn contains_stream(streams: &[u64], target: u64) -> bool {
    let mut index = 0;
    while index < streams.len() {
        if streams[index] == target {
            return true;
        }
        index += 1;
    }
    false
}

const fn is_in_range(value: u64, minimum: u64, maximum: u64) -> bool {
    value >= minimum && value <= maximum
}

fn validate_word_range(word_offset: u128, word_count: u128) -> Result<u128, RandomInputError> {
    let range_end = word_offset
        .checked_add(word_count)
        .ok_or(RandomInputError::WordRangeAdditionOverflow)?;
    if word_offset > WORD_OFFSET_MAXIMUM {
        return Err(RandomInputError::WordOffsetOutOfRange);
    }
    if word_count != 0 && range_end - 1 > WORD_OFFSET_MAXIMUM {
        return Err(RandomInputError::WordRangeOutOfRange);
    }
    Ok(range_end)
}

#[cfg(test)]
mod when_word_ranges_are_scheduled_tests;
