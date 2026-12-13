//! Behavior tests for activation-cache authentication mismatches.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{NormalizedLayoutTransform, TensorView};
use crate::engine::ActivationCache;

use super::super::OperatorError;
use super::super::kernel_test_support::{consume_dense_cache, record_dense_cache};
use super::when_activation_cache_is_used_tests::{DenseCacheFixture, dense_cache_fixture};

const BATCH_IDENTITY: &str = "batch-0001";
const DENSE_INVOCATION: &str = "output.dense";
const WRONG_GENERATION: &str = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff";

#[derive(Clone, Copy, Debug)]
enum CacheAuthenticationMutation {
    DuplicateForward,
    WrongGeneration,
    WrongBatch,
    WrongInvocation,
    WrongDescriptor,
}

fn apply_authentication_mutation(
    mutation: CacheAuthenticationMutation,
    activation_cache: &mut ActivationCache,
    generation_id: &str,
    input_candidates: (&TensorView<'_, f32>, &TensorView<'_, f32>),
    weight: &TensorView<'_, f32>,
    bias: &TensorView<'_, f32>,
    result_gradient: &TensorView<'_, f32>,
) -> Result<(), OperatorError> {
    let (input, substitute_input) = input_candidates;
    if matches!(mutation, CacheAuthenticationMutation::DuplicateForward) {
        return record_dense_cache(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            DENSE_INVOCATION,
            input,
            weight,
            bias,
        )
        .map(drop);
    }
    let candidate_generation = if matches!(mutation, CacheAuthenticationMutation::WrongGeneration) {
        WRONG_GENERATION
    } else {
        generation_id
    };
    let candidate_batch = if matches!(mutation, CacheAuthenticationMutation::WrongBatch) {
        "batch-0002"
    } else {
        BATCH_IDENTITY
    };
    let candidate_invocation = if matches!(mutation, CacheAuthenticationMutation::WrongInvocation) {
        "output.other-dense"
    } else {
        DENSE_INVOCATION
    };
    let candidate_input = if matches!(mutation, CacheAuthenticationMutation::WrongDescriptor) {
        substitute_input
    } else {
        input
    };
    consume_dense_cache(
        activation_cache,
        candidate_generation,
        candidate_batch,
        candidate_invocation,
        candidate_input,
        weight,
        result_gradient,
    )
    .map(drop)
}

fn cache_authentication_observation(
    mutation: CacheAuthenticationMutation,
) -> Result<(Option<OperatorError>, bool), Box<dyn Error>> {
    let DenseCacheFixture {
        mut activation_cache,
        generation_id,
        input,
        weight,
        bias,
        result_gradient,
    } = dense_cache_fixture(BATCH_IDENTITY)?;
    let input_view = input.view()?;
    let substitute_input_view = input.admit_view(
        input.shape().clone(),
        &[2, 1],
        0,
        &[0, 1],
        NormalizedLayoutTransform::new(&[1, 0], &[1, 1])?,
    )?;
    let weight_view = weight.view()?;
    let bias_view = bias.view()?;
    let result_gradient_view = result_gradient.view()?;
    record_dense_cache(
        &mut activation_cache,
        &generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input_view,
        &weight_view,
        &bias_view,
    )?;
    let mismatched = apply_authentication_mutation(
        mutation,
        &mut activation_cache,
        &generation_id,
        (&input_view, &substitute_input_view),
        &weight_view,
        &bias_view,
        &result_gradient_view,
    );
    let matching = consume_dense_cache(
        &mut activation_cache,
        &generation_id,
        BATCH_IDENTITY,
        DENSE_INVOCATION,
        &input_view,
        &weight_view,
        &result_gradient_view,
    );
    Ok((mismatched.err(), matching.is_ok()))
}

#[rstest]
#[case::duplicate_forward(CacheAuthenticationMutation::DuplicateForward)]
#[case::wrong_generation(CacheAuthenticationMutation::WrongGeneration)]
#[case::wrong_batch(CacheAuthenticationMutation::WrongBatch)]
#[case::wrong_invocation(CacheAuthenticationMutation::WrongInvocation)]
#[case::wrong_descriptor(CacheAuthenticationMutation::WrongDescriptor)]
fn should_preserve_original_entry_when_cache_authentication_refuses(
    #[case] mutation: CacheAuthenticationMutation,
) -> Result<(), Box<dyn Error>> {
    // Given: one dense entry and one named duplicate or authenticated substitution.

    // When: the isolated mutation runs before an exact matching consumption.
    let (mismatched_error, matching_succeeded) = cache_authentication_observation(mutation)?;

    // Then: the mutation is typed without consuming the original cache entry.
    assert_eq!(mismatched_error, Some(OperatorError::StaleOrMissingCache));
    assert!(matching_succeeded);
    Ok(())
}
