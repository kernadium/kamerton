//! CubeCL consumer proofs for the exact shared Philox leaf and range scheduling.

use super::{construct_stream, generate_words};
use kamerton_determinism::philox4x32_10;
use kamerton_determinism::test_support::{
    assert_distinct_word_range_storage, assert_invalid_word_range_refusals,
    assert_philox_official_vectors, assert_unaligned_word_range_matches,
};

#[test]
fn should_match_all_official_vectors_when_cubecl_consumes_shared_philox() {
    // Given: all three official Random123 vectors bound by PRNG-001.
    // When: CubeCL supplies the shared Philox implementation.
    // Then: each complete output matches the corresponding published vector.
    assert_philox_official_vectors(philox4x32_10);
}

#[test]
fn should_match_frozen_words_when_cubecl_generates_unaligned_range() {
    // Given: one registered stream, nonzero seed, and cross-block word address.
    // When: CubeCL supplies its real construct_stream and generate_words facade operations.
    // Then: every word matches the retained cross-language known answer.
    assert_unaligned_word_range_matches(construct_stream, generate_words);
}

#[test]
fn should_return_distinct_storage_when_cubecl_generates_same_word_range_twice() {
    // Given: one nonempty checked word-range request.
    // When: CubeCL evaluates it twice through its shared facade.
    // Then: values repeat exactly while independently allocated output storage remains fresh.
    assert_distinct_word_range_storage(construct_stream, generate_words);
}

#[test]
fn should_refuse_before_output_when_cubecl_receives_invalid_stream_or_range() {
    // Given: one unassigned stream and the three frozen invalid-range classes.
    // When: CubeCL evaluates each invalid request through its shared facade.
    // Then: each request returns its exact typed refusal without a partial vector.
    assert_invalid_word_range_refusals(construct_stream, generate_words);
}
