//! Physical runner-composition tests over complete resident rust_burn training candidates.

use std::error::Error;

use kamerton_configuration::OptimizerVariant;
use kamerton_contracts::v1::TensorShape;

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::{initialize, initialize_rocm_unregistered};

#[test]
fn should_refuse_invalid_initialization_identity_before_runtime_binding()
-> Result<(), Box<dyn Error>> {
    // Given: a valid optimizer configuration and a host engine that cannot bind the ROCm adapter.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;

    // When: runner construction receives a noncanonical initialization-event identity.
    let record = crate::test_support::initialization_record(
        &configuration,
        engine.parameter_generation_id().as_str(),
    )?;
    let observed = BurnTrainingState::new(configuration, engine, record, "not-a-sha256");

    // Then: reset-continuity authentication precedes any runtime adapter or state allocation.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::InvalidInitializationEventIdentity)
    ));
    Ok(())
}

#[rstest::rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::q8(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_adopt_resident_candidate_when_both_losses_and_optimizers_train(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: each mandatory optimizer on its existing complete MSE or CE graph fixture.
    let configuration = training_configuration(variant)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let source_ledger = state.generation_ledger_payload().to_vec();
    assert_eq!(
        state.generation_ledger_sha256(),
        kamerton_cryptography::sha256_hex(&source_ledger)
    );
    let source_generation = state.engine().parameter_generation_id().clone();

    // When: reverse and optimizer execution build a resident candidate, then a newer forward
    // cache exists at the exact adoption boundary.
    let candidate = prepare_candidate(&mut state, "runner-success")?;
    let next_generation = candidate
        .parameter_registry()
        .generation_id()
        .as_str()
        .to_owned();
    assert_eq!(
        candidate.source_parameter_generation_id(),
        &source_generation
    );
    assert!(candidate.loss().is_finite());
    assert_eq!(candidate.batch_identity(), "runner-success");
    forward_fixture(&mut state, "runner-cache-before-adoption")?;
    assert!(state.activation_cache().is_some());
    state.adopt_training_step(candidate)?;

    // Then: parameters and optimizer state join atomically and the superseded cache is gone.
    assert_eq!(
        state.engine().parameter_generation_id().as_str(),
        next_generation
    );
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        next_generation
    );
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        1
    );
    assert!(state.activation_cache().is_none());
    assert_eq!(state.generation_ledger_payload(), source_ledger);
    assert_eq!(
        state.generation_ledger_sha256(),
        kamerton_cryptography::sha256_hex(&source_ledger)
    );
    Ok(())
}

#[test]
fn should_preserve_live_state_and_cache_when_sibling_candidate_is_stale()
-> Result<(), Box<dyn Error>> {
    // Given: two ownership-distinct candidates prepared from the same live generation.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let first = prepare_candidate(&mut state, "runner-sibling")?;
    let second = prepare_candidate(&mut state, "runner-sibling")?;
    assert_eq!(
        first.parameter_registry().generation_id(),
        second.parameter_registry().generation_id()
    );
    state.adopt_training_step(first)?;
    forward_fixture(&mut state, "runner-current-cache")?;
    let current_generation = state.engine().parameter_generation_id().clone();

    // When: the sibling candidate attempts adoption after its source generation was replaced.
    let observed = state.adopt_training_step(second);

    // Then: exact source-generation authentication refuses before any live owner changes.
    assert!(matches!(observed, Err(BurnTrainingError::StaleCandidate)));
    assert_eq!(
        state.engine().parameter_generation_id(),
        &current_generation
    );
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        current_generation.as_str()
    );
    assert_eq!(
        state
            .activation_cache()
            .map(BurnActivationCache::batch_identity),
        Some("runner-current-cache")
    );
    Ok(())
}

#[test]
fn should_preserve_live_state_when_candidate_names_a_different_device() -> Result<(), Box<dyn Error>>
{
    // Given: one complete candidate whose resident allocations belong to the live device.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let mut candidate = prepare_candidate(&mut state, "runner-device")?;
    let generation = state.engine().parameter_generation_id().clone();
    forward_fixture(&mut state, "runner-device-cache")?;

    // When: only its retained device identity is made foreign; no second device is provisioned.
    candidate.device = crate::graph_support::rocm_autodiff_device(1);
    let observed = state.adopt_training_step(candidate);

    // Then: adoption refuses before moving tensors or invalidating the current cache.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::CandidateDeviceMismatch)
    ));
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        generation.as_str()
    );
    assert_eq!(
        state
            .activation_cache()
            .map(BurnActivationCache::batch_identity),
        Some("runner-device-cache")
    );
    Ok(())
}

#[test]
fn should_preserve_forward_authority_when_training_target_fails_prevalidation()
-> Result<(), Box<dyn Error>> {
    // Given: a valid latest forward authority and unchanged fresh optimizer generation.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let forward = forward_fixture(&mut state, "runner-prevalidation")?;
    let generation = state.engine().parameter_generation_id().clone();
    let wrong_shape = TensorShape::new(&[2, 1])?;

    // When: target shape authentication refuses before rust_burn gives up the tape.
    let observed = state.prepare_training_step(
        &forward,
        &BurnGraphTarget::MeanSquaredError {
            shape: &wrong_shape,
            values: &[0.0, 1.0],
        },
        "runner-prevalidation",
    );

    // Then: the exact forward cache, parameters, and optimizer state remain live.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::Backward {
            source: BurnGraphBackwardError::TargetShapeMismatch { .. }
        })
    ));
    assert_eq!(state.engine().parameter_generation_id(), &generation);
    assert_eq!(
        state.optimizer_state().parameter_generation_id(),
        generation.as_str()
    );
    assert_eq!(
        state
            .activation_cache()
            .map(BurnActivationCache::batch_identity),
        Some("runner-prevalidation")
    );
    Ok(())
}

pub(super) use crate::test_support::training_execution::{forward_fixture, prepare_candidate};
