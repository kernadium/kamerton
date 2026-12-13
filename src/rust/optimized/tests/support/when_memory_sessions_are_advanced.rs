//! Actual optimized session owners and the same route's ordinary native publication.

use crate::fixture::{FINAL, Fixture, Result, training_inputs};
use kamerton_optimized::runner::MemoryTrainingSession;
use kamerton_runner_support::memory_envelope::encode_request;
use rstest::rstest;

#[rstest]
fn should_retain_exact_native_state_when_portable_session_calls_advance(
    #[values(false, true)] bf16: bool,
    #[values(false, true)] hybrid: bool,
) -> Result<()> {
    // Given: one genuine initialized portable route and its ordinary native train-step.
    let fixture = Fixture::new(bf16, hybrid)?;
    let initial = fixture.initialize()?;
    let inputs = training_inputs(&initial)?;
    let step = fixture.run(
        "step",
        "train-step",
        fixture.configuration(true)?,
        inputs.clone(),
        &[
            "output",
            "backward_output",
            "gradient_snapshot",
            "next_parameters",
            "next_optimizer_state",
            "next_optimizer_state_tensorpack",
            "next_neuron_reset_ledger",
        ],
        None,
    )?;
    assert_eq!(step.code, Some(0));
    let request = std::fs::read(step.root.join("request.json"))?;
    let borrowed = inputs
        .iter()
        .map(|(name, bytes)| (*name, bytes.as_slice()))
        .collect::<Vec<_>>();
    let mut session = MemoryTrainingSession::from_envelope(&encode_request(&request, &borrowed)?)?;
    // When: the exact same route performs its first update through a retained in-memory owner.
    assert!(session.advance(1)?.is_finite());
    assert_eq!(session.completed_steps(), 1);
    let snapshot = session.snapshot()?;
    // Then: every final artifact agrees with its own ordinary route; invalid counts mutate nothing.
    for role in FINAL {
        assert_eq!(
            snapshot
                .iter()
                .find(|(name, _)| *name == role)
                .ok_or("snapshot role absent")?
                .1,
            step.output(role)?,
            "{role}"
        );
    }
    assert_eq!(
        session
            .advance(0)
            .err()
            .ok_or("zero chunk succeeded")?
            .exit_code(),
        2
    );
    assert_eq!(session.snapshot()?, snapshot);
    assert!(session.advance(1)?.is_finite());
    assert_eq!(session.completed_steps(), 2);
    assert_ne!(session.snapshot()?, snapshot);
    Ok(())
}
