//! Direct unit contract tests for closed stream membership and PRNG-001 word-range scheduling.

use rstest::rstest;

use crate::{
    CASE_GENERATION_STREAM_BASE, CASE_GENERATION_STREAM_MAXIMUM, INPUT_STREAM_BASE,
    NEURON_RESET_STREAM_BASE, NEURON_RESET_STREAM_MAXIMUM, NORMAL_STREAM_BASE,
    NORMAL_STREAM_MAXIMUM, PARAMETER_UNIFORM_STREAM_BASE, PARAMETER_UNIFORM_STREAM_MAXIMUM,
    RandomInputError, TARGET_STREAM_BASE,
};

use super::{
    WORD_OFFSET_MAXIMUM, construct_stream, decode_word_offset, generate_words, philox_word_at,
};

#[rstest]
#[case::parameter_uniform_base(PARAMETER_UNIFORM_STREAM_BASE)]
#[case::parameter_uniform_maximum(PARAMETER_UNIFORM_STREAM_MAXIMUM)]
#[case::normal_base(NORMAL_STREAM_BASE)]
#[case::normal_maximum(NORMAL_STREAM_MAXIMUM)]
#[case::input_zero(INPUT_STREAM_BASE)]
#[case::input_three(INPUT_STREAM_BASE + 3)]
#[case::input_four(INPUT_STREAM_BASE + 4)]
#[case::input_six(INPUT_STREAM_BASE + 6)]
#[case::target_zero(TARGET_STREAM_BASE)]
#[case::target_one(TARGET_STREAM_BASE + 1)]
#[case::target_three(TARGET_STREAM_BASE + 3)]
#[case::target_four(TARGET_STREAM_BASE + 4)]
#[case::target_six(TARGET_STREAM_BASE + 6)]
#[case::neuron_reset_base(NEURON_RESET_STREAM_BASE)]
#[case::neuron_reset_maximum(NEURON_RESET_STREAM_MAXIMUM)]
#[case::case_generation_base(CASE_GENERATION_STREAM_BASE)]
#[case::case_generation_maximum(CASE_GENERATION_STREAM_MAXIMUM)]
fn should_retain_stream_fields_when_stream_id_is_in_closed_registry(#[case] stream_id: u64) {
    // Given: one registered stream identity and a distinct root seed.
    let expected_seed = 0x1122_3344_5566_7788;

    // When: the stream constructor admits the identity.
    let constructed = construct_stream(stream_id, expected_seed);

    // Then: both exact stream identity and root seed are retained verbatim.
    assert_eq!(
        constructed.map(|stream| (stream.stream_id(), stream.seed())),
        Ok((stream_id, expected_seed))
    );
}

#[rstest]
#[case::zero_outside(0)]
#[case::before_parameter_uniform(PARAMETER_UNIFORM_STREAM_BASE - 1)]
#[case::after_parameter_uniform(PARAMETER_UNIFORM_STREAM_MAXIMUM + 1)]
#[case::before_normal(NORMAL_STREAM_BASE - 1)]
#[case::after_normal(NORMAL_STREAM_MAXIMUM + 1)]
#[case::before_input(INPUT_STREAM_BASE - 1)]
#[case::input_gap_one(INPUT_STREAM_BASE + 1)]
#[case::input_gap_two(INPUT_STREAM_BASE + 2)]
#[case::input_gap_five(INPUT_STREAM_BASE + 5)]
#[case::input_gap_seven(INPUT_STREAM_BASE + 7)]
#[case::before_target(TARGET_STREAM_BASE - 1)]
#[case::target_gap_two(TARGET_STREAM_BASE + 2)]
#[case::target_gap_five(TARGET_STREAM_BASE + 5)]
#[case::target_gap_seven(TARGET_STREAM_BASE + 7)]
#[case::before_neuron_reset(NEURON_RESET_STREAM_BASE - 1)]
#[case::after_neuron_reset(NEURON_RESET_STREAM_MAXIMUM + 1)]
#[case::before_case_generation(CASE_GENERATION_STREAM_BASE - 1)]
#[case::after_case_generation(CASE_GENERATION_STREAM_MAXIMUM + 1)]
fn should_refuse_construction_when_stream_id_is_outside_registry(#[case] stream_id: u64) {
    // Given: one unregistered stream identity on a domain neighbor or sparse gap.
    let root_seed = 0x2233_4455_6677_8899;

    // When: construction checks closed membership.
    let refusal = construct_stream(stream_id, root_seed);

    // Then: the exact unregistered identity is refused.
    assert_eq!(
        refusal,
        Err(RandomInputError::UnassignedStreamId { stream_id })
    );
}

#[rstest]
#[case::origin_offset(0, (0, 0))]
#[case::unaligned_block_offset(7, (1, 3))]
#[case::maximum_offset(WORD_OFFSET_MAXIMUM, (u64::MAX, 3))]
fn should_decode_counter_and_lane_when_offset_is_within_domain(
    #[case] word_offset: u128,
    #[case] expected_coordinates: (u64, u8),
) {
    // Given: one valid word offset inside the 66-bit PRNG-001 address domain.

    // When: the word offset is decoded into its Philox block counter and lane.
    let decoded_maximum = decode_word_offset(word_offset);

    // Then: the decoded block counter and two-bit lane match exact bit partitioning.
    assert_eq!(decoded_maximum, Ok(expected_coordinates));
}

#[test]
fn should_refuse_decode_when_offset_exceeds_domain() {
    // Given: the first word offset immediately past the 66-bit address maximum.
    let overflowing_offset = WORD_OFFSET_MAXIMUM + 1;

    // When: offset decoding validates the 66-bit bound.
    let refusal = decode_word_offset(overflowing_offset);

    // Then: decoding refuses before computing block coordinates.
    assert_eq!(refusal, Err(RandomInputError::WordOffsetOutOfRange));
}

#[rstest]
#[case::block_one_lane_three(1, 3, 0xDE4F_61DA)]
#[case::block_two_lane_two(2, 2, 0xF63C_DD80)]
fn should_return_exact_word_when_block_and_lane_are_valid(
    #[case] block_counter: u64,
    #[case] lane: u8,
    #[case] expected_word: u32,
) {
    // Given: a validated registered stream and valid Philox block and lane coordinates.
    let stream_result = construct_stream(PARAMETER_UNIFORM_STREAM_BASE + 1, 0x0123_4567_89AB_CDEF);

    // When: the single word is evaluated directly at those coordinates.
    let observed_word =
        stream_result.and_then(|stream| philox_word_at(&stream, block_counter, lane));

    // Then: the returned word equals the retained Philox lane value.
    assert_eq!(observed_word, Ok(expected_word));
}

#[test]
fn should_refuse_word_lookup_when_lane_exceeds_three() {
    // Given: an admitted stream and the first invalid Philox lane index.
    let stream_result = construct_stream(PARAMETER_UNIFORM_STREAM_BASE, 0);

    // When: word lookup checks the closed four-lane bound.
    let refusal = stream_result.and_then(|stream| philox_word_at(&stream, 0, 4));

    // Then: lane validation fails with LaneOutOfRange.
    assert_eq!(refusal, Err(RandomInputError::LaneOutOfRange { lane: 4 }));
}

#[rstest]
#[case::domain_origin(0)]
#[case::domain_maximum(WORD_OFFSET_MAXIMUM)]
fn should_return_empty_vector_when_zero_words_are_requested(#[case] word_offset: u128) {
    // Given: a registered stream and a valid word offset with zero requested words.
    let stream_result = construct_stream(PARAMETER_UNIFORM_STREAM_BASE, 0);

    // When: range generation handles a zero-length slice without subtracting from range_end.
    let words = stream_result.and_then(|stream| generate_words(&stream, word_offset, 0));

    // Then: zero-length generation succeeds cleanly with an empty host vector.
    assert_eq!(words, Ok(Vec::new()));
}

#[rstest]
#[case::cross_block_unaligned(
    PARAMETER_UNIFORM_STREAM_BASE + 1,
    0x0123_4567_89AB_CDEF,
    7,
    5,
    vec![0xDE4F_61DA, 0xE89D_747C, 0x423C_7FD4, 0xF63C_DD80, 0xF52F_A462]
)]
#[case::inclusive_terminal_word(
    PARAMETER_UNIFORM_STREAM_BASE,
    0,
    WORD_OFFSET_MAXIMUM,
    1,
    vec![0x3CA5_C064]
)]
#[case::inclusive_terminal_pair(
    PARAMETER_UNIFORM_STREAM_BASE,
    0,
    WORD_OFFSET_MAXIMUM - 1,
    2,
    vec![0x41A3_3495, 0x3CA5_C064]
)]
fn should_generate_words_when_range_bounds_are_valid(
    #[case] stream_id: u64,
    #[case] root_seed: u64,
    #[case] word_offset: u128,
    #[case] word_count: u128,
    #[case] expected_words: Vec<u32>,
) {
    // Given: one registered stream and a non-empty range extending up to or within the 66-bit bound.
    let stream_result = construct_stream(stream_id, root_seed);

    // When: the complete word range is generated.
    let words = stream_result.and_then(|stream| generate_words(&stream, word_offset, word_count));

    // Then: the materialized words match the exact reference coordinates.
    assert_eq!(words, Ok(expected_words));
}

#[rstest]
#[case::addition_overflow(u128::MAX, 1, RandomInputError::WordRangeAdditionOverflow)]
#[case::offset_past_domain_zero_count(
    WORD_OFFSET_MAXIMUM + 1,
    0,
    RandomInputError::WordOffsetOutOfRange
)]
#[case::offset_past_domain_nonzero_count(
    WORD_OFFSET_MAXIMUM + 1,
    1,
    RandomInputError::WordOffsetOutOfRange
)]
#[case::range_past_domain(WORD_OFFSET_MAXIMUM, 2, RandomInputError::WordRangeOutOfRange)]
fn should_refuse_range_before_allocation_when_domain_bounds_fail(
    #[case] word_offset: u128,
    #[case] word_count: u128,
    #[case] expected_error: RandomInputError,
) {
    // Given: a registered stream and an overflowing or out-of-domain word range.
    let stream_result = construct_stream(PARAMETER_UNIFORM_STREAM_BASE, 0);

    // When: range validation runs prior to reservation.
    let refusal = stream_result.and_then(|stream| generate_words(&stream, word_offset, word_count));

    // Then: the exact domain refusal is returned before any allocation occurs.
    assert_eq!(refusal, Err(expected_error));
}
