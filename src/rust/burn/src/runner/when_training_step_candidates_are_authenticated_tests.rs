//! Physical source-optimizer-snapshot authentication tests for prepared training candidates.

use std::error::Error;

use kamerton_configuration::{InitializationRecord, OptimizerVariant};

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::{BurnEngineStateDump, dump_state, initialize_rocm_unregistered, load_state};
use crate::runner::when_training_state_is_composed_tests::{forward_fixture, prepare_candidate};

struct PostStepCheckpoint {
    parameters: BurnEngineStateDump,
    optimizer: BurnOptimizerStateDump,
    initialization_record: InitializationRecord,
}

#[test]
fn should_refuse_candidate_prepared_before_optimizer_checkpoint_load() -> Result<(), Box<dyn Error>>
{
    // Given: a parameter-restored runner whose fresh optimizer prepares a candidate.
    let checkpoint = post_step_checkpoint()?;
    let mut state = fresh_runner_at(&checkpoint)?;
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        0
    );
    let stale_candidate = prepare_candidate(&mut state, "candidate-before-optimizer-load")?;
    let source_generation = state.engine().parameter_generation_id().clone();

    // And: a matching checkpoint replaces that exact source state with genuine post-step state.
    load_optimizer_state(&mut state, checkpoint.optimizer.as_load_artifacts())?;
    assert_eq!(state.engine().parameter_generation_id(), &source_generation);
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        1
    );
    forward_fixture(&mut state, "cache-after-optimizer-load")?;

    // When: the pre-load candidate attempts adoption despite matching parameter lineage.
    let observed = state.adopt_training_step(stale_candidate);

    // Then: exact optimizer-snapshot association refuses without changing live state or cache.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::CandidateOptimizerStateMismatch)
    ));
    assert_eq!(state.engine().parameter_generation_id(), &source_generation);
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        1
    );
    assert_eq!(cache_identity(&state), Some("cache-after-optimizer-load"));
    Ok(())
}

#[test]
fn should_refuse_candidate_prepared_by_a_distinct_optimizer_owner() -> Result<(), Box<dyn Error>> {
    // Given: same-device runners with matching parameters but genuinely different optimizer state.
    let checkpoint = post_step_checkpoint()?;
    let mut live = fresh_runner_at(&checkpoint)?;
    load_optimizer_state(&mut live, checkpoint.optimizer.as_load_artifacts())?;
    let mut sibling = fresh_runner_at(&checkpoint)?;
    assert_eq!(
        live.engine().parameter_generation_id(),
        sibling.engine().parameter_generation_id()
    );
    assert_eq!(live.optimizer_state().cohort_ages().update_count_value(), 1);
    assert_eq!(
        sibling.optimizer_state().cohort_ages().update_count_value(),
        0
    );
    assert_ne!(
        dump_optimizer_state(&live)?,
        dump_optimizer_state(&sibling)?
    );

    // When: the fresh sibling prepares a metadata-compatible candidate for the live owner.
    let sibling_candidate = prepare_candidate(&mut sibling, "candidate-from-sibling-owner")?;
    let live_generation = live.engine().parameter_generation_id().clone();
    forward_fixture(&mut live, "live-owner-cache")?;
    let observed = live.adopt_training_step(sibling_candidate);

    // Then: owner identity refuses the fork without replacing state, parameters, or cache.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::CandidateOptimizerStateMismatch)
    ));
    assert_eq!(live.engine().parameter_generation_id(), &live_generation);
    assert_eq!(live.optimizer_state().cohort_ages().update_count_value(), 1);
    assert_eq!(cache_identity(&live), Some("live-owner-cache"));
    Ok(())
}

fn post_step_checkpoint() -> Result<PostStepCheckpoint, Box<dyn Error>> {
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut source = crate::test_support::training_state(configuration, engine)?;
    let candidate = prepare_candidate(&mut source, "checkpoint-source-step")?;
    source.adopt_training_step(candidate)?;
    Ok(PostStepCheckpoint {
        parameters: dump_state(source.engine())?,
        optimizer: dump_optimizer_state(&source)?,
        initialization_record: source.initialization_record().clone(),
    })
}

fn fresh_runner_at(checkpoint: &PostStepCheckpoint) -> Result<BurnTrainingState, Box<dyn Error>> {
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let mut engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    load_state(
        &mut engine,
        checkpoint.parameters.bytes(),
        checkpoint.parameters.artifact(),
    )?;
    Ok(BurnTrainingState::new(
        configuration,
        engine,
        checkpoint.initialization_record.clone(),
        &checkpoint.initialization_record.sha256()?,
    )?)
}

fn cache_identity(state: &BurnTrainingState) -> Option<&str> {
    state
        .activation_cache()
        .map(BurnActivationCache::batch_identity)
}
