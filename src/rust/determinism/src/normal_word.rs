//! Pure Philox word observation for an already checked finite normal address.

use crate::{NORMAL_STREAM_BASE, NORMAL_STREAM_MAXIMUM, RandomInputError};

#[derive(Clone, Copy)]
pub(super) struct NormalStream {
    stream_id: u64,
    seed: u64,
}

impl NormalStream {
    #[cfg(test)]
    pub(super) const fn seed(self) -> u64 {
        self.seed
    }

    #[cfg(test)]
    pub(super) const fn stream_id(self) -> u64 {
        self.stream_id
    }
}

pub(super) fn construct_stream(
    stream_id: u64,
    seed: u64,
) -> Result<NormalStream, RandomInputError> {
    if !(NORMAL_STREAM_BASE..=NORMAL_STREAM_MAXIMUM).contains(&stream_id) {
        return Err(RandomInputError::UnassignedStreamId { stream_id });
    }
    Ok(NormalStream { stream_id, seed })
}

pub(super) fn philox_word_at(
    stream: &NormalStream,
    block_counter: u64,
    lane: u8,
) -> Result<u32, RandomInputError> {
    if lane > 3 {
        return Err(RandomInputError::LaneOutOfRange { lane });
    }
    Ok(
        crate::philox::words_at_coordinates(stream.stream_id, stream.seed, block_counter)
            [usize::from(lane)],
    )
}
