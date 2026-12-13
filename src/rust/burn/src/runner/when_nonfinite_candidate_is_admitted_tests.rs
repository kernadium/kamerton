//! Defensive candidate loss taxonomy preserves the original atomic adoption guards.

use super::*;
use crate::test_support::training_execution::prepare_candidate;
use kamerton_configuration::OptimizerVariant;

#[test]
fn should_preserve_live_state_when_a_defensive_candidate_loss_guard_detects_nan()
-> Result<(), Box<dyn std::error::Error>> {
    // Given: a genuine complete CPU candidate; the private loss field is faulted after preparation.
    let configuration = crate::test_support::with_execution(
        crate::test_support::training_configuration(OptimizerVariant::AdamW32)?,
        &crate::engine::when_cpu_graph_is_executed_tests::execution("fp32"),
    )?;
    let engine = crate::engine::initialize_cpu_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let parameters = crate::engine::dump_state(state.engine())?;
    let optimizer = dump_optimizer_state(&state)?;
    let mut candidate = prepare_candidate(&mut state, "defensive-loss")?;
    candidate.loss = f32::NAN;
    // When: the existing final candidate guard runs before any ownership move.
    let result = state.adopt_training_step(candidate);
    // Then: it preserves the specific finite cause and exact state, not CandidateMismatch.
    assert!(matches!(
        result,
        Err(BurnTrainingError::Backward {
            source: BurnGraphBackwardError::NonFiniteBoundaryValue { .. },
        })
    ));
    assert_eq!(crate::engine::dump_state(state.engine())?, parameters);
    assert_eq!(dump_optimizer_state(&state)?, optimizer);
    Ok(())
}
