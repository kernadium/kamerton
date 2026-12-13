//! Session residency and authentic initial admission through actual educational owners.

use super::memory_request_test_support::{InitialState, record_payload};
use super::{MemoryTrainingSession, memory_envelope::encode_request};
use rstest::rstest;

#[rstest]
#[case::bf16("bf16")]
#[case::fp32("fp32")]
fn should_capture_only_on_explicit_save_when_training_calls_share_resident_owners(
    #[case] dtype: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    // Given: a complete ordinary initial train-step request with authenticated memory artifacts.
    let request = InitialState::new(dtype)?.train_step_request()?;
    let inputs = request
        .inputs
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_slice()))
        .collect::<Vec<_>>();
    let envelope = encode_request(&request.bytes, &inputs)?;
    let mut session = MemoryTrainingSession::from_envelope(&envelope)?;
    let _ = super::training::training_step::capture_observation::take();
    // When: two calls advance the exact same owners, with an adjacent invalid chunk between them.
    assert!(session.advance(2)?.is_finite());
    assert_eq!(session.completed_steps(), 2);
    assert_eq!(
        session
            .advance(0)
            .err()
            .ok_or("invalid chunk succeeded")?
            .exit_code(),
        2
    );
    assert!(session.advance(2)?.is_finite());
    assert_eq!(session.completed_steps(), 4);
    // Then: no state artifact was captured during training; explicit save observes exactly four updates.
    assert_eq!(
        super::training::training_step::capture_observation::take(),
        0
    );
    let snapshot = session.snapshot()?;
    assert_eq!(
        super::training::training_step::capture_observation::take(),
        1
    );
    let tensorpack = &snapshot
        .iter()
        .find(|(name, _)| *name == "next_optimizer_state_tensorpack")
        .ok_or("optimizer snapshot absent")?
        .1;
    assert_eq!(
        record_payload(tensorpack, "optimizer_state.update_count")?,
        4_u64.to_le_bytes()
    );
    Ok(())
}
