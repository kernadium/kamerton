//! Finite indexed Marsaglia normal conversion over the registered PRNG-001 address window.

use super::normal_word::{NormalStream as RandomStream, construct_stream, philox_word_at};
use crate::convert_normal_word_pair as convert_word_pair;
use crate::{NormalAddress, NormalMath, RandomInputError, normal_address};

const MAXIMUM_ATTEMPT_COUNT: u32 = 256;

/// Converts one indexed coordinate to a deterministic binary32 normal value.
///
/// Exactly 256 candidate pairs are addressable. No fallback distribution or unbounded retry is
/// permitted.
///
/// # Errors
///
/// Returns a typed address, word-source, strict-math, or finite-window exhaustion refusal.
pub fn indexed_normal<Math: NormalMath + ?Sized>(
    key: u64,
    random_matrix_ordinal: u64,
    element_index: u64,
    normal_math: &mut Math,
) -> Result<f32, RandomInputError> {
    indexed_normal_with_source(
        key,
        random_matrix_ordinal,
        element_index,
        normal_math,
        &mut PhiloxNormalWordSource,
    )
}

fn indexed_normal_with_source<Math: NormalMath + ?Sized, Source: NormalWordSource + ?Sized>(
    key: u64,
    random_matrix_ordinal: u64,
    element_index: u64,
    normal_math: &mut Math,
    word_source: &mut Source,
) -> Result<f32, RandomInputError> {
    sample_with_source(key, normal_math, word_source, |attempt| {
        normal_address(random_matrix_ordinal, element_index, attempt)
    })
}

fn sample_with_source<Math: NormalMath + ?Sized, Source: NormalWordSource + ?Sized>(
    key: u64,
    normal_math: &mut Math,
    word_source: &mut Source,
    address: impl Fn(u32) -> Result<NormalAddress, RandomInputError>,
) -> Result<f32, RandomInputError> {
    address(0)?;
    for sampler_attempt in 0..MAXIMUM_ATTEMPT_COUNT {
        let address = address(sampler_attempt)?;
        let stream = construct_stream(address.stream_id(), key)?;
        let first_word = word_source.read(stream, address.block_counter(), address.first_lane())?;
        let second_word =
            word_source.read(stream, address.block_counter(), address.second_lane())?;
        if let Some(value) = convert_word_pair(first_word, second_word, normal_math)? {
            return Ok(value);
        }
    }
    Err(RandomInputError::NormalSamplerWindowExhausted)
}

trait NormalWordSource {
    fn read(
        &mut self,
        stream: RandomStream,
        block_counter: u64,
        lane: u8,
    ) -> Result<u32, RandomInputError>;
}

struct PhiloxNormalWordSource;

impl NormalWordSource for PhiloxNormalWordSource {
    fn read(
        &mut self,
        stream: RandomStream,
        block_counter: u64,
        lane: u8,
    ) -> Result<u32, RandomInputError> {
        philox_word_at(&stream, block_counter, lane)
    }
}

#[cfg(test)]
mod when_an_indexed_normal_is_converted {
    use rstest::rstest;

    use super::{
        NormalMath, NormalWordSource, RandomInputError, RandomStream, convert_word_pair,
        indexed_normal, indexed_normal_with_source,
    };
    use crate::normal_address;

    struct RetainedNormalMath {
        radius_bits: u32,
        logarithm_bits: u32,
        numerator_bits: u32,
        quotient_bits: u32,
        multiplier_bits: u32,
        operation_count: usize,
    }

    impl NormalMath for RetainedNormalMath {
        fn identity(&self) -> &str {
            "retained_strict_math_kat_v1"
        }

        fn log32(&mut self, value: f32) -> Result<f32, RandomInputError> {
            assert_eq!(value.to_bits(), self.radius_bits);
            self.operation_count += 1;
            Ok(f32::from_bits(self.logarithm_bits))
        }

        fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError> {
            assert_eq!(numerator.to_bits(), self.numerator_bits);
            assert_eq!(denominator.to_bits(), self.radius_bits);
            self.operation_count += 1;
            Ok(f32::from_bits(self.quotient_bits))
        }

        fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError> {
            assert_eq!(value.to_bits(), self.quotient_bits);
            self.operation_count += 1;
            Ok(f32::from_bits(self.multiplier_bits))
        }
    }

    struct NormalKat {
        key: u64,
        matrix: u64,
        element: u64,
        radius: u32,
        logarithm: u32,
        numerator: u32,
        quotient: u32,
        multiplier: u32,
        expected: u32,
    }

    #[rstest]
    #[case::seed_zero_attempt_one(NormalKat {
        key: 0, matrix: 0, element: 0, radius: 0x3F47_EEB0, logarithm: 0xBE7D_218B,
        numerator: 0x3EFD_218B, quotient: 0x3F22_0F04, multiplier: 0x3F4B_AF01,
        expected: 0xBE9E_2D6B,
    })]
    #[case::seed_one_attempt_one(NormalKat {
        key: 1, matrix: 1, element: 1, radius: 0x3F0E_10AB, logarithm: 0xBF16_C1A0,
        numerator: 0x3F96_C1A0, quotient: 0x4007_D4AD, multiplier: 0x3FBA_796E,
        expected: 0x3F87_9096,
    })]
    #[case::seed_five_attempt_zero(NormalKat {
        key: 5, matrix: 0, element: 0, radius: 0x3C2F_2018, logarithm: 0xC091_3BDF,
        numerator: 0x4111_3BDF, quotient: 0x4454_4DE8, multiplier: 0x41E9_2173,
        expected: 0x400C_54F2,
    })]
    #[case::maximum_address(NormalKat {
        key: u64::MAX, matrix: 300_000_001, element: u64::MAX, radius: 0x3ECF_3AF1,
        logarithm: 0xBF67_8CEE, numerator: 0x3FE7_8CEE, quotient: 0x408F_059C,
        multiplier: 0x4007_4D7A, expected: 0xBF03_8FE7,
    })]
    fn should_match_retained_bits_when_indexed_normal_is_converted(#[case] kat: NormalKat) {
        // Given: a retained provider authenticating all three strict-math inputs.
        let mut math = RetainedNormalMath {
            radius_bits: kat.radius,
            logarithm_bits: kat.logarithm,
            numerator_bits: kat.numerator,
            quotient_bits: kat.quotient,
            multiplier_bits: kat.multiplier,
            operation_count: 0,
        };

        // When: the indexed coordinate is converted.
        let observed = indexed_normal(kat.key, kat.matrix, kat.element, &mut math);

        // Then: output and strict operation count match the retained answer.
        assert_eq!(observed.map(f32::to_bits), Ok(kat.expected));
        assert_eq!(math.operation_count, 3);
    }

    struct RecordingMath {
        operation_count: usize,
        refusal: Option<RandomInputError>,
    }

    impl NormalMath for RecordingMath {
        fn identity(&self) -> &str {
            "recording_test_double"
        }

        fn log32(&mut self, value: f32) -> Result<f32, RandomInputError> {
            self.operation_count += 1;
            if let Some(refusal) = self.refusal {
                Err(refusal)
            } else {
                Ok(value)
            }
        }

        fn divide32(&mut self, numerator: f32, denominator: f32) -> Result<f32, RandomInputError> {
            self.operation_count += 1;
            Ok(numerator / denominator)
        }

        fn square_root32(&mut self, value: f32) -> Result<f32, RandomInputError> {
            self.operation_count += 1;
            Ok(value)
        }
    }

    #[rstest]
    #[case::radius_greater_than_one(0, 0)]
    #[case::radius_equals_one(0, 0x8000_0000)]
    #[case::radius_zero(0x8000_0000, 0x8000_0000)]
    fn should_reject_before_math_when_radius_is_outside_open_disk(
        #[case] first_word: u32,
        #[case] second_word: u32,
    ) {
        // Given: a word pair outside the open unit disk and recording math.
        let mut math = RecordingMath {
            operation_count: 0,
            refusal: None,
        };

        // When: candidate conversion evaluates its binary32 radius.
        let observed = convert_word_pair(first_word, second_word, &mut math);

        // Then: it returns no value without reaching strict math.
        assert_eq!(observed, Ok(None));
        assert_eq!(math.operation_count, 0);
    }

    #[test]
    fn should_refuse_address_before_math_when_matrix_is_outside_domain() {
        // Given: an out-of-domain matrix ordinal and recording math.
        let mut math = RecordingMath {
            operation_count: 0,
            refusal: None,
        };

        // When: indexed conversion validates the address.
        let observed = indexed_normal(0, 300_000_002, 0, &mut math);

        // Then: exact refusal precedes every strict operation.
        assert_eq!(
            observed,
            Err(RandomInputError::RandomMatrixOrdinalOutOfRange)
        );
        assert_eq!(math.operation_count, 0);
    }

    #[test]
    fn should_propagate_exact_refusal_when_math_provider_refuses() {
        // Given: an injected provider refusal on the first accepted candidate.
        let refusal = RandomInputError::StrictScalarSemanticsUnsupported;
        let mut math = RecordingMath {
            operation_count: 0,
            refusal: Some(refusal),
        };

        // When: indexed conversion reaches that provider.
        let observed = indexed_normal(5, 0, 0, &mut math);

        // Then: the exact refusal is not relabeled or swallowed.
        assert_eq!(observed, Err(refusal));
        assert_eq!(math.operation_count, 1);
    }

    struct ForcedRejectedWords {
        expected_key: u64,
        expected_matrix: u64,
        expected_element: u64,
        read_count: usize,
    }

    impl NormalWordSource for ForcedRejectedWords {
        fn read(
            &mut self,
            stream: RandomStream,
            block_counter: u64,
            lane: u8,
        ) -> Result<u32, RandomInputError> {
            let attempt = (self.read_count / 2) as u32;
            let expected = normal_address(self.expected_matrix, self.expected_element, attempt)?;
            let expected_lane = if self.read_count.is_multiple_of(2) {
                expected.first_lane()
            } else {
                expected.second_lane()
            };
            assert_eq!(stream.seed(), self.expected_key);
            assert_eq!(stream.stream_id(), expected.stream_id());
            assert_eq!(block_counter, expected.block_counter());
            assert_eq!(lane, expected_lane);
            self.read_count += 1;
            Ok(0)
        }
    }

    #[test]
    fn should_read_complete_window_when_every_pair_is_rejected() {
        // Given: a source whose finite window contains only rejected pairs.
        let mut source = ForcedRejectedWords {
            expected_key: 0x0123,
            expected_matrix: 3,
            expected_element: 5,
            read_count: 0,
        };
        let mut math = RecordingMath {
            operation_count: 0,
            refusal: None,
        };

        // When: conversion consumes all 256 pairs.
        let observed = indexed_normal_with_source(0x0123, 3, 5, &mut math, &mut source);

        // Then: exact exhaustion follows 512 reads and zero math operations.
        assert_eq!(
            observed,
            Err(RandomInputError::NormalSamplerWindowExhausted)
        );
        assert_eq!(source.read_count, 512);
        assert_eq!(math.operation_count, 0);
    }
}
