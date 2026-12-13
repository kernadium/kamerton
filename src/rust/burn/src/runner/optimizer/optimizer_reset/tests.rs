//! Physical numeric, continuity, and ownership tests for rust_burn resident optimizer reset.

use std::error::Error;

use kamerton_configuration::{OptimizerVariant, ParameterShapePlan};
use kamerton_cryptography::sha256_hex;

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::{dump_state, initialize_selected_unregistered};
use crate::optimizer::{OptimizerResetCoordinate, OptimizerResetError};
use crate::runner::{dump_optimizer_state, load_optimizer_state};

#[path = "tests/assertions.rs"]
mod assertions;
#[path = "tests/support.rs"]
mod support;
use crate::test_support::training_execution::{forward_fixture, prepare_candidate};
use assertions::{assert_optimizer_transition, assert_parameter_transition};
use support::{
    ACTION_SHA256, DeterministicMaterialProvider, POLICY_SHA256, ProviderFault, records,
};

#[cfg(feature = "cpu")]
pub(crate) fn detected_reset_failure(fault: f32) -> Result<BurnTrainingError, Box<dyn Error>> {
    let configuration = configuration(OptimizerVariant::AdamW32, Some("fp32"))?;
    let engine = initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let parameters = dump_state(state.engine())?;
    let optimizer = dump_optimizer_state(&state)?;
    forward_fixture(&mut state, "nonfinite-reset-cache")?;
    let provider = DeterministicMaterialProvider::new(
        ParameterShapePlan::new(state.configuration().model_configuration()),
        ProviderFault::Nonfinite(fault),
    );
    let error = state
        .prepare_optimizer_reset(
            &[OptimizerResetCoordinate::new(0, 1)],
            ACTION_SHA256,
            Some(POLICY_SHA256),
            &provider,
        )
        .err()
        .ok_or("nonfinite reset material was admitted")?;
    assert_eq!(provider.calls(), 1);
    assert_eq!(dump_state(state.engine())?, parameters);
    assert_eq!(dump_optimizer_state(&state)?, optimizer);
    assert_cache_identity(&state, Some("nonfinite-reset-cache"));
    Ok(error)
}

#[cfg(feature = "rocm")]
#[rstest::rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::q8(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_reset_and_continue_training_when_both_optimizer_variants_are_resident(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: the explicit GPU selection and both mandatory optimizer fixtures.
    // When: the shared helper prepares and adopts resets before resuming training.
    let result = exercise_reset_and_continue(None, variant);
    // Then: exact reset transitions, preserved authority and continuation assertions must pass.
    result
}

#[cfg(feature = "cpu")]
#[rstest::rstest]
#[case::bf16_adamw("bf16", OptimizerVariant::AdamW32)]
#[case::bf16_q8("bf16", OptimizerVariant::HybridBlockwiseAdamW8Bit)]
#[case::fp32_adamw("fp32", OptimizerVariant::AdamW32)]
#[case::fp32_q8("fp32", OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_reset_and_continue_the_shared_cpu_model_for_both_stores(
    #[case] dtype: &str,
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: both independent CPU store identities and existing mandatory optimizer fixtures.
    // When: the same production reset/adoption path continues and exercises refusals.
    exercise_reset_and_continue(Some(dtype), variant)?;
    exercise_invalid_material_and_authority(Some(dtype))?;
    // Then: the shared helpers require exact transitions and preserved owners on every refusal.
    Ok(())
}

fn exercise_reset_and_continue(
    cpu_dtype: Option<&str>,
    variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: a nonzero resident generation, optimizer state, continuity ledger, and live cache.
    let configuration = configuration(variant, cpu_dtype)?;
    let engine = initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let first_step = prepare_candidate(&mut state, "reset-source-step")?;
    state.adopt_training_step(first_step)?;
    let before_parameters = dump_state(state.engine())?;
    let before_optimizer = dump_optimizer_state(&state)?;
    forward_fixture(&mut state, "reset-preserved-cache")?;
    let source_count = state.optimizer_state().cohort_ages().update_count_value();
    let source_generation = state.engine().parameter_generation_id().clone();
    let plan = ParameterShapePlan::new(state.configuration().model_configuration());
    let provider = DeterministicMaterialProvider::new(plan, ProviderFault::None);
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    // When: a complete reset candidate is prepared, observed, and atomically adopted.
    let candidate = state.prepare_optimizer_reset(
        &coordinates,
        ACTION_SHA256,
        Some(POLICY_SHA256),
        &provider,
    )?;

    assert_eq!(provider.calls(), 1);
    assert_registry_is_autodiff(candidate.parameter_registry());
    assert_eq!(state.engine().parameter_generation_id(), &source_generation);
    assert_eq!(dump_state(state.engine())?, before_parameters);
    assert_eq!(dump_optimizer_state(&state)?, before_optimizer);
    assert_cache_identity(&state, Some("reset-preserved-cache"));
    assert_publication(
        &candidate,
        &state,
        variant,
        &source_generation,
        source_count,
    );
    state.adopt_optimizer_reset(candidate)?;

    // Then: only selected values reset, continuity advances, and later training succeeds.
    let after_parameters = dump_state(state.engine())?;
    let after_optimizer = dump_optimizer_state(&state)?;
    let publication = state
        .last_reset_publication()
        .ok_or("missing reset event")?;
    let selections = publication.event().selected_slices();
    assert_parameter_transition(
        &plan,
        &records(before_parameters.bytes())?,
        &records(after_parameters.bytes())?,
        selections,
    )?;
    assert_optimizer_transition(
        &plan,
        &records(before_optimizer.state_tensorpack_bytes())?,
        &records(after_optimizer.state_tensorpack_bytes())?,
        selections,
    )?;
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        source_count
    );
    assert!(state.activation_cache().is_none());
    let second_step = prepare_candidate(&mut state, "reset-successor-step")?;
    state.adopt_training_step(second_step)?;
    assert_eq!(
        state.optimizer_state().cohort_ages().update_count_value(),
        source_count + 1
    );
    Ok(())
}

#[cfg(feature = "rocm")]
#[test]
fn should_preserve_live_owners_when_material_or_candidate_authority_is_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: the explicit GPU selection and forged material/stale candidate authorities.
    // When: the shared helper attempts preparation and invalid adoption.
    let result = exercise_invalid_material_and_authority(None);
    // Then: typed refusals and byte-exact preservation assertions must pass.
    result
}

fn exercise_invalid_material_and_authority(cpu_dtype: Option<&str>) -> Result<(), Box<dyn Error>> {
    // Given: a live parameter/state/cache owner and a provider with forged material identity.
    let configuration = configuration(OptimizerVariant::AdamW32, cpu_dtype)?;
    let engine = initialize_selected_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let coordinates = [OptimizerResetCoordinate::new(0, 1)];
    let plan = ParameterShapePlan::new(state.configuration().model_configuration());
    let forged = DeterministicMaterialProvider::new(plan, ProviderFault::WrongDigest);
    let before_parameters = dump_state(state.engine())?;
    let before_optimizer = dump_optimizer_state(&state)?;
    forward_fixture(&mut state, "reset-refusal-cache")?;

    // When: material authentication and later stale-candidate adoption are attempted.
    let observed =
        state.prepare_optimizer_reset(&coordinates, ACTION_SHA256, Some(POLICY_SHA256), &forged);

    // Then: each refusal precedes publication and preserves the exact current owners and cache.
    assert!(matches!(
        observed,
        Err(BurnTrainingError::OptimizerReset {
            source: OptimizerResetError::InvalidMaterial("tensor binding")
        })
    ));
    assert_eq!(forged.calls(), 1);
    assert_eq!(dump_state(state.engine())?, before_parameters);
    assert_eq!(dump_optimizer_state(&state)?, before_optimizer);
    assert_cache_identity(&state, Some("reset-refusal-cache"));

    let provider = DeterministicMaterialProvider::new(plan, ProviderFault::None);
    let stale = state.prepare_optimizer_reset(
        &coordinates,
        ACTION_SHA256,
        Some(POLICY_SHA256),
        &provider,
    )?;
    let checkpoint = dump_optimizer_state(&state)?;
    load_optimizer_state(&mut state, checkpoint.as_load_artifacts())?;
    forward_fixture(&mut state, "reset-stale-cache")?;
    let live_generation = state.engine().parameter_generation_id().clone();

    let observed = state.adopt_optimizer_reset(stale);

    assert!(matches!(
        observed,
        Err(BurnTrainingError::CandidateOptimizerStateMismatch)
    ));
    assert_eq!(state.engine().parameter_generation_id(), &live_generation);
    assert_eq!(dump_optimizer_state(&state)?, checkpoint);
    assert_cache_identity(&state, Some("reset-stale-cache"));
    Ok(())
}

fn assert_cache_identity(state: &BurnTrainingState, expected: Option<&str>) {
    assert_eq!(
        state.activation_cache().map(|cache| cache.batch_identity()),
        expected
    );
}

fn assert_registry_is_autodiff(registry: &BurnParameterRegistry) {
    assert!(registry.entries().iter().all(|entry| {
        entry
            .rank_one_tensor()
            .is_some_and(|tensor| tensor.device().is_autodiff())
            || entry
                .rank_two_tensor()
                .is_some_and(|tensor| tensor.device().is_autodiff())
    }));
}

fn assert_publication(
    candidate: &BurnTrainingResetCandidate,
    state: &BurnTrainingState,
    variant: OptimizerVariant,
    source_generation: &BurnParameterGenerationId,
    source_count: u64,
) {
    let publication = candidate.publication();
    let event = publication.event();
    assert_eq!(event.action_identity_sha256(), ACTION_SHA256);
    assert_eq!(
        event.initialization_event_identity_sha256(),
        state.initialization_event_identity_sha256()
    );
    assert_eq!(event.policy_identity_sha256(), Some(POLICY_SHA256));
    assert_eq!(
        event.parameter_seed(),
        format!("0x{:016x}", state.initialization_record.parameter_seed())
    );
    assert_eq!(event.optimizer_variant(), variant);
    assert_eq!(
        event.pre_parameter_generation_id(),
        source_generation.as_str()
    );
    assert_eq!(
        event.post_parameter_generation_id(),
        candidate.parameter_registry().generation_id().as_str()
    );
    assert_eq!(event.selected_slices().len(), 1);
    assert_eq!(
        event.selected_slices()[0].selection().coordinate(),
        OptimizerResetCoordinate::new(0, 1)
    );
    assert_eq!(
        event.selected_slices()[0]
            .selection()
            .neuron_reset_generation(),
        1
    );
    assert_eq!(
        event.pre_generation_ledger_sha256(),
        state.generation_ledger_sha256()
    );
    assert_eq!(
        event.post_generation_ledger_sha256(),
        publication.generation_ledger_sha256()
    );
    assert_eq!(
        publication.generation_ledger_sha256(),
        sha256_hex(publication.generation_ledger_payload())
    );
    assert_eq!(
        publication.event_sha256(),
        sha256_hex(publication.event_payload())
    );
    assert_eq!(
        candidate
            .optimizer_state()
            .cohort_ages()
            .update_count_value(),
        source_count
    );
}

fn configuration(
    variant: OptimizerVariant,
    cpu_dtype: Option<&str>,
) -> Result<kamerton_configuration::AdmittedConfiguration, Box<dyn Error>> {
    let configuration = training_configuration(variant)?;
    match cpu_dtype {
        None => Ok(configuration),
        #[cfg(feature = "cpu")]
        Some(dtype) => Ok(crate::test_support::with_execution(
            configuration,
            &crate::engine::when_cpu_graph_is_executed_tests::execution(dtype),
        )?),
        #[cfg(not(feature = "cpu"))]
        Some(_) => Err("CPU was not compiled into this test build".into()),
    }
}
