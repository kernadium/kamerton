//! Shared consumer assertions, called with each engine facade's real determinism operations.

use crate::{NormalMath, RandomInputError, RandomStream};

fn generate_from_seed(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
    generate: fn(&RandomStream, u128, u128) -> Result<Vec<u32>, RandomInputError>,
    seed: u64,
    stream_id: u64,
    word_offset: u128,
    word_count: u128,
) -> Result<Vec<u32>, RandomInputError> {
    construct(stream_id, seed).and_then(|stream| generate(&stream, word_offset, word_count))
}

/// Asserts that every registered stream identity and nonzero seed is retained verbatim.
///
/// # Panics
/// Panics if any assigned stream identity fails construction or alters its identity or seed.
pub fn assert_assigned_streams_retained(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
) {
    let stream_ids = [
        0x1000_0000_0000_0000,
        0x1000_0000_11E1_A301,
        0x1800_0000_0000_0000,
        0x1800_0008_F0D1_80FF,
        0x2000_0000_0000_0000,
        0x2000_0000_0000_0003,
        0x2000_0000_0000_0004,
        0x2000_0000_0000_0006,
        0x3000_0000_0000_0000,
        0x3000_0000_0000_0001,
        0x3000_0000_0000_0003,
        0x3000_0000_0000_0004,
        0x3000_0000_0000_0006,
        0x4000_0000_0000_0000,
        0x4FFF_FFFD_2D8C_BCFF,
        0x5000_0000_0000_0000,
        0x5000_0000_0000_0006,
    ];
    let seed = 0x0123_4567_89AB_CDEF;
    let observed = stream_ids.map(|stream_id| {
        construct(stream_id, seed).map(|stream| (stream.stream_id(), stream.seed()))
    });
    for (index, stream_id) in stream_ids.into_iter().enumerate() {
        assert_eq!(observed[index], Ok((stream_id, seed)));
    }
}

/// Asserts that representative gaps and bounds outside closed stream ranges return exact errors.
///
/// # Panics
/// Panics if an unassigned stream identity is accepted or returns an unexpected error variant.
pub fn assert_unassigned_streams_refused(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
) {
    let stream_ids = [
        0,
        0x1000_0000_11E1_A302,
        0x17FF_FFFF_FFFF_FFFF,
        0x1800_0008_F0D1_8100,
        0x2000_0000_0000_0001,
        0x2000_0000_0000_0002,
        0x2000_0000_0000_0005,
        0x2000_0000_0000_0007,
        0x3000_0000_0000_0002,
        0x3000_0000_0000_0005,
        0x3000_0000_0000_0007,
        0x4FFF_FFFD_2D8C_BD00,
        0x5000_0000_0000_0007,
    ];
    let observed = stream_ids.map(|stream_id| construct(stream_id, 0));
    for (index, stream_id) in stream_ids.into_iter().enumerate() {
        assert_eq!(
            observed[index],
            Err(RandomInputError::UnassignedStreamId { stream_id })
        );
    }
}

/// Asserts all three official Random123 Philox4x32-10 known answer vectors.
///
/// # Panics
/// Panics if any counter/key vector produces words differing from Random123.
pub fn assert_philox_official_vectors(philox: fn([u32; 4], [u32; 2]) -> [u32; 4]) {
    let cases = [
        (
            [0, 0, 0, 0],
            [0, 0],
            [0x6627_E8D5, 0xE169_C58D, 0xBC57_AC4C, 0x9B00_DBD8],
        ),
        (
            [u32::MAX, u32::MAX, u32::MAX, u32::MAX],
            [u32::MAX, u32::MAX],
            [0x408F_276D, 0x41C8_3B0E, 0xA20B_C7C6, 0x6D54_51FD],
        ),
        (
            [0x243F_6A88, 0x85A3_08D3, 0x1319_8A2E, 0x0370_7344],
            [0xA409_3822, 0x299F_31D0],
            [0xD16C_FE09, 0x94FD_CCEB, 0x5001_E420, 0x2412_6EA1],
        ),
    ];
    let observed = cases.map(|(counter, key, _)| philox(counter, key));
    for (index, (_, _, expected)) in cases.into_iter().enumerate() {
        assert_eq!(observed[index], expected);
    }
}

/// Asserts the retained cross-language unaligned word-range answer.
///
/// # Panics
/// Panics if the generated cross-block slice diverges from the retained known answer.
pub fn assert_unaligned_word_range_matches(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
    generate: fn(&RandomStream, u128, u128) -> Result<Vec<u32>, RandomInputError>,
) {
    let observed = generate_from_seed(
        construct,
        generate,
        0x0123_4567_89AB_CDEF,
        0x1000_0000_0000_0001,
        7,
        5,
    );
    assert_eq!(
        observed,
        Ok(vec![
            0xDE4F_61DA,
            0xE89D_747C,
            0x423C_7FD4,
            0xF63C_DD80,
            0xF52F_A462,
        ])
    );
}

/// Asserts repeated identical word-range calls match in value with distinct owned allocations.
///
/// # Panics
/// Panics if outputs differ or alias the same backing buffer.
pub fn assert_distinct_word_range_storage(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
    generate: fn(&RandomStream, u128, u128) -> Result<Vec<u32>, RandomInputError>,
) {
    let first = generate_from_seed(construct, generate, 0, 0x1000_0000_0000_0000, 0, 4);
    let second = generate_from_seed(construct, generate, 0, 0x1000_0000_0000_0000, 0, 4);
    assert!(matches!(
        (&first, &second),
        (Ok(first), Ok(second)) if first == second && first.as_ptr() != second.as_ptr()
    ));
}

/// Asserts exact typed refusals before output allocation for unassigned stream and invalid ranges.
///
/// # Panics
/// Panics if any invalid request yields `Ok` or a different refusal variant.
pub fn assert_invalid_word_range_refusals(
    construct: fn(u64, u64) -> Result<RandomStream, RandomInputError>,
    generate: fn(&RandomStream, u128, u128) -> Result<Vec<u32>, RandomInputError>,
) {
    let unassigned = construct(0, 0);
    let addition_overflow =
        generate_from_seed(construct, generate, 0, 0x1000_0000_0000_0000, u128::MAX, 1);
    let offset_out_of_range = generate_from_seed(
        construct,
        generate,
        0,
        0x1000_0000_0000_0000,
        1_u128 << 66,
        0,
    );
    let range_out_of_range = generate_from_seed(
        construct,
        generate,
        0,
        0x1000_0000_0000_0000,
        (1_u128 << 66) - 1,
        2,
    );
    assert_eq!(
        unassigned,
        Err(RandomInputError::UnassignedStreamId { stream_id: 0 })
    );
    assert_eq!(
        addition_overflow,
        Err(RandomInputError::WordRangeAdditionOverflow)
    );
    assert_eq!(
        offset_out_of_range,
        Err(RandomInputError::WordOffsetOutOfRange)
    );
    assert_eq!(
        range_out_of_range,
        Err(RandomInputError::WordRangeOutOfRange)
    );
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum LogarithmPolicy {
    Unlimited,
    FailAt(usize),
}

/// Deterministic unit-multiplier [`NormalMath`] test double that counts scalar operations and
/// optionally refuses starting at a configured logarithm call ordinal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CountingUnitMath {
    identity: &'static str,
    policy: LogarithmPolicy,
    operation_count: usize,
    logarithm_count: usize,
}

impl CountingUnitMath {
    /// Creates an unlimited unit-multiplier math double.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            identity: "unit_multiplier_test_double",
            policy: LogarithmPolicy::Unlimited,
            operation_count: 0,
            logarithm_count: 0,
        }
    }

    /// Creates a unit-multiplier math double that refuses once `limit` logarithms are reached.
    #[must_use]
    pub const fn fail_at_logarithm(limit: usize) -> Self {
        Self {
            identity: "fail_after_partial_materialization_test_double",
            policy: LogarithmPolicy::FailAt(limit),
            operation_count: 0,
            logarithm_count: 0,
        }
    }

    /// Returns the total scalar operations executed against this double.
    #[must_use]
    pub const fn operation_count(&self) -> usize {
        self.operation_count
    }

    /// Returns the total logarithm calls executed against this double.
    #[must_use]
    pub const fn logarithm_count(&self) -> usize {
        self.logarithm_count
    }
}

impl NormalMath for CountingUnitMath {
    fn identity(&self) -> &str {
        self.identity
    }

    fn log32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        assert!(value > 0.0 && value < 1.0);
        self.operation_count += 1;
        self.logarithm_count += 1;
        match self.policy {
            LogarithmPolicy::FailAt(limit) if self.logarithm_count >= limit => {
                Err(RandomInputError::StrictScalarSemanticsUnsupported)
            }
            LogarithmPolicy::Unlimited | LogarithmPolicy::FailAt(_) => Ok(-0.5),
        }
    }

    fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError> {
        assert_eq!(numerator, 1.0);
        assert!(denominator > 0.0 && denominator < 1.0);
        self.operation_count += 1;
        Ok(1.0)
    }

    fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError> {
        assert_eq!(value, 1.0);
        self.operation_count += 1;
        Ok(1.0)
    }
}
