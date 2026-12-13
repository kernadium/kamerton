//! Train-step, backward and cached forward agree with each other inside the one memory route.

use super::memory_request_test_support::{
    InitialState, TRAIN_STEP_OUTPUTS, bytes_of, names, record_payload,
};
use kamerton_host_runner::selftest::artifacts::forward_records;
use rstest::rstest;
use std::error::Error;

#[rstest]
#[case::fp32("fp32")]
#[case::bf16("bf16")]
fn should_advance_one_update_from_the_forward_prediction_when_train_step_executes_in_memory(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: in-memory initial state and the forward result on the same batch.
    let state = InitialState::new(dtype)?;
    let forward = state.graph("forward", &["output", "loss"])?;

    // When: train-step consumes the complete initial state in memory.
    let step = state.train_step()?;

    // Then: the step predicts as forward does, reports the forward loss and applies one update.
    assert_eq!(names(&step), TRAIN_STEP_OUTPUTS);
    assert_eq!(bytes_of(&step, "output")?, bytes_of(&forward, "output")?);
    assert_eq!(
        record_payload(bytes_of(&step, "backward_output")?, "loss")?,
        record_payload(bytes_of(&forward, "loss")?, "loss")?
    );
    assert_eq!(
        record_payload(
            bytes_of(&step, "next_optimizer_state_tensorpack")?,
            "optimizer_state.update_count"
        )?,
        1_u64.to_le_bytes()
    );
    assert_ne!(bytes_of(&step, "next_parameters")?, state.parameters()?);
    Ok(())
}

#[rstest]
#[case::fp32("fp32")]
#[case::bf16("bf16")]
fn should_return_the_train_step_gradients_when_backward_executes_in_memory(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: in-memory initial state and the train-step outputs on the same batch.
    let state = InitialState::new(dtype)?;
    let step = state.train_step()?;

    // When: graph-only backward runs in memory on the same parameters and batch.
    let backward = state.graph("backward", &["backward_output", "gradient_snapshot"])?;

    // Then: both entries of the one route return the same reverse-pass bytes.
    assert_eq!(names(&backward), ["backward_output", "gradient_snapshot"]);
    for role in ["backward_output", "gradient_snapshot"] {
        assert_eq!(bytes_of(&backward, role)?, bytes_of(&step, role)?, "{role}");
    }
    Ok(())
}

#[rstest]
#[case::fp32("fp32")]
#[case::bf16("bf16")]
fn should_return_the_plain_forward_bytes_when_forward_also_publishes_its_activation_cache(
    #[case] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: in-memory initial state and the plain forward on the same batch.
    let state = InitialState::new(dtype)?;
    let plain = state.graph("forward", &["output", "loss"])?;

    // When: the same forward also publishes its activation cache in memory.
    let cached = state.graph("forward", &["output", "loss", "activation_cache"])?;

    // Then: prediction and loss are unchanged and the cache retains that same prediction.
    assert_eq!(names(&cached), ["output", "loss", "activation_cache"]);
    for role in ["output", "loss"] {
        assert_eq!(bytes_of(&cached, role)?, bytes_of(&plain, role)?, "{role}");
    }
    let retained = forward_records(bytes_of(&cached, "activation_cache")?, 2, "prediction")?;
    assert_eq!(
        record_payload(&retained, "prediction")?,
        record_payload(bytes_of(&plain, "output")?, "output")?
    );
    Ok(())
}
