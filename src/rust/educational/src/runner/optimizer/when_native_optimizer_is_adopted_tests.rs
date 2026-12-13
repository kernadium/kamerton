//! Native generation/fingerprint separation and all-or-nothing paired adoption.

use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

use super::super::{NativeOptimizerError, apply_native_optimizer};
use super::native_optimizer::PreparedOptimizerStep;
use super::native_optimizer_test_support::{
    apply, binary32, fixture, freeze, gradients, snapshot, state_records,
};
use super::optimizer_parameter_source::RegistryParameterSource;
use crate::configuration::{OptimizerVariant, ParameterShapePlan};
use crate::engine;
use crate::optimizer::{self, OptimizerStateBindings, OptimizerStepError};

#[rstest]
#[case::adamw32(OptimizerVariant::AdamW32)]
#[case::hybrid(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_commit_new_generation_and_reject_stale_gradients_when_parameters_are_all_frozen(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: real engine gradients and a complete all-frozen optimizer transaction.
    let mut live = fixture(variant, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let before = snapshot(&live)?;
    // When: both complete owners are adopted even though every parameter byte is unchanged.
    apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    let after = snapshot(&live)?;
    // Then: only the transaction identity and update receipt advance; old gradients are stale.
    assert_eq!(before.0.bytes(), after.0.bytes());
    assert_eq!(
        before.0.artifact().parameter_fingerprint_sha256(),
        after.0.artifact().parameter_fingerprint_sha256()
    );
    assert_ne!(
        before.0.artifact().parameter_generation_id(),
        after.0.artifact().parameter_generation_id()
    );
    assert_ne!(
        live.engine.parameter_generation_id(),
        live.engine
            .parameter_registry()
            .parameter_fingerprint_sha256()
    );
    assert_eq!(
        live.engine.parameter_generation_id(),
        live.optimizer.optimizer_state().parameter_generation_id()
    );
    let mut prior_records = state_records(&before.1)?;
    let mut next_records = state_records(&after.1)?;
    assert_eq!(
        next_records
            .iter()
            .find(|record| record.name().as_str() == "optimizer_state.update_count")
            .ok_or("receipt")?
            .payload(),
        &1_u64.to_le_bytes()
    );
    prior_records.retain(|record| record.name().as_str() != "optimizer_state.update_count");
    next_records.retain(|record| record.name().as_str() != "optimizer_state.update_count");
    assert_eq!(next_records, prior_records);
    let refused = apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    );
    assert!(matches!(
        refused,
        Err(NativeOptimizerError::Optimizer(
            OptimizerStepError::ParameterGenerationMismatch
        ))
    ));
    assert_eq!(snapshot(&live)?, after);
    apply(&mut live, true)?;
    assert_ne!(
        live.engine.parameter_generation_id(),
        after.0.artifact().parameter_generation_id().as_str()
    );
    assert_eq!(snapshot(&live)?.0.bytes(), before.0.bytes());
    Ok(())
}

#[rstest]
#[case::fp32_adamw_active(OptimizerVariant::AdamW32, false, false)]
#[case::fp32_adamw_frozen(OptimizerVariant::AdamW32, false, true)]
#[case::bf16_adamw_active(OptimizerVariant::AdamW32, true, false)]
#[case::bf16_adamw_frozen(OptimizerVariant::AdamW32, true, true)]
#[case::fp32_hybrid_active(OptimizerVariant::HybridBlockwiseAdamW8Bit, false, false)]
#[case::fp32_hybrid_frozen(OptimizerVariant::HybridBlockwiseAdamW8Bit, false, true)]
#[case::bf16_hybrid_active(OptimizerVariant::HybridBlockwiseAdamW8Bit, true, false)]
#[case::bf16_hybrid_frozen(OptimizerVariant::HybridBlockwiseAdamW8Bit, true, true)]
fn should_preserve_later_generation_and_exact_continuation_when_pair_is_reloaded(
    #[case] variant: OptimizerVariant,
    #[case] bf16: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a committed noninitial generation and its independently fingerprinted parameter payload.
    let mut uninterrupted = fixture(variant, bf16)?;
    apply(&mut uninterrupted, frozen)?;
    let saved = snapshot(&uninterrupted)?;
    let mut resumed = fixture(variant, bf16)?;
    // When: native checkpoint/load authenticates parameters and their matching optimizer member.
    engine::load_state(
        &mut resumed.engine,
        resumed.configuration.model_configuration(),
        saved.0.bytes(),
        saved.0.artifact(),
    )?;
    let plan = ParameterShapePlan::new(resumed.configuration.model_configuration());
    let source = RegistryParameterSource::new(resumed.engine.parameter_registry());
    resumed.optimizer = optimizer::load_state(
        &OptimizerStateBindings::new(&plan, &resumed.configuration, &source)?,
        &saved.1,
        saved.1.descriptor_bytes().len() as u64,
        &sha256_hex(saved.1.descriptor_bytes()),
        &resumed.initialization_record,
    )?;
    // Then: loading retains the transaction identity, and the next full transaction agrees exactly.
    assert_eq!(snapshot(&resumed)?, saved);
    apply(&mut uninterrupted, frozen)?;
    apply(&mut resumed, frozen)?;
    assert_eq!(snapshot(&resumed)?, snapshot(&uninterrupted)?);
    Ok(())
}

#[test]
fn should_preserve_live_pair_and_cache_when_completed_candidate_is_stale()
-> Result<(), Box<dyn Error>> {
    // Given: two prepared candidates from one source and a live owner already advanced by one.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let stale = PreparedOptimizerStep::prepare(
        &live.engine,
        &live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    let input = binary32(2.0)?;
    let target = binary32(0.5)?;
    let forward = engine::forward(
        &mut live.engine,
        *live
            .configuration
            .workload_configuration()
            .ok_or("workload")?,
        &input.view()?,
        "retained",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let cache = live.engine.activation_cache().map(std::ptr::from_ref);
    let before = snapshot(&live)?;
    // When: the complete but stale private candidate attempts adoption.
    let refused = stale.adopt(&mut live.engine, &mut live.optimizer);
    // Then: neither live member changes and the original live forward authority remains usable.
    assert!(matches!(
        refused,
        Err(NativeOptimizerError::Optimizer(
            OptimizerStepError::ParameterGenerationMismatch
        ))
    ));
    assert_eq!(snapshot(&live)?, before);
    assert_eq!(
        live.engine.activation_cache().map(std::ptr::from_ref),
        cache
    );
    engine::backward(
        &mut live.engine,
        &forward,
        &engine::GraphTarget::MeanSquaredError(target.view()?),
        "retained",
    )?;
    Ok(())
}

#[test]
fn should_verify_fingerprint_independently_when_checkpoint_carries_later_generation()
-> Result<(), Box<dyn Error>> {
    // Given: an authentic frozen transaction generation with unchanged parameter bytes.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    apply(&mut live, true)?;
    let before = snapshot(&live)?;
    let artifact = before.0.artifact();
    let false_fingerprint = engine::EngineStateArtifact::new(
        artifact.byte_count(),
        artifact.sha256(),
        artifact.parameter_generation_id().clone(),
        "0".repeat(64),
    )?;
    // When: load receives the true generation and file digest but a false parameter fingerprint.
    let refused = engine::load_state(
        &mut live.engine,
        live.configuration.model_configuration(),
        before.0.bytes(),
        &false_fingerprint,
    );
    // Then: fingerprint refusal leaves both complete live members untouched.
    assert_eq!(
        refused,
        Err(engine::EngineStateError::ParameterFingerprintMismatch)
    );
    assert_eq!(snapshot(&live)?, before);
    Ok(())
}

#[test]
fn should_refuse_changed_optimizer_owner_even_when_parameter_generation_is_unchanged()
-> Result<(), Box<dyn Error>> {
    // Given: an active successor and a complete prepared update from its nonzero moment state.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    apply(&mut live, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let prepared = PreparedOptimizerStep::prepare(
        &live.engine,
        &live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    let generation = live.engine.parameter_generation_id().to_owned();
    let plan = ParameterShapePlan::new(live.configuration.model_configuration());
    let source = RegistryParameterSource::new(live.engine.parameter_registry());
    let changed = optimizer::create_state(
        live.configuration
            .optimizer_configuration()
            .ok_or("policy")?,
        &plan,
        &source,
    )?;
    live.optimizer = optimizer::OptimizerStateAndLedger::new(
        changed,
        live.optimizer.neuron_reset_generation_ledger().clone(),
    );
    let before = snapshot(&live)?;
    // When: only the optimizer owner has changed since candidate preparation.
    let refused = prepared.adopt(&mut live.engine, &mut live.optimizer);
    // Then: equal parameter identity cannot bypass complete prior-state authentication.
    assert!(matches!(
        refused,
        Err(NativeOptimizerError::Optimizer(
            OptimizerStepError::ParameterGenerationMismatch
        ))
    ));
    assert_eq!(live.engine.parameter_generation_id(), generation);
    assert_eq!(snapshot(&live)?, before);
    Ok(())
}

#[test]
fn should_refuse_changed_parameter_fingerprint_even_when_generation_is_unchanged()
-> Result<(), Box<dyn Error>> {
    // Given: a prepared candidate and another independently valid payload carrying the same declared generation.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let prepared = PreparedOptimizerStep::prepare(
        &live.engine,
        &live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    let mut foreign = fixture(OptimizerVariant::AdamW32, false)?;
    apply(&mut foreign, false)?;
    let changed = snapshot(&foreign)?.0;
    let artifact = engine::EngineStateArtifact::new(
        changed.artifact().byte_count(),
        changed.artifact().sha256(),
        live.engine
            .parameter_registry()
            .generation_identity()
            .clone(),
        changed.artifact().parameter_fingerprint_sha256(),
    )?;
    engine::load_state(
        &mut live.engine,
        live.configuration.model_configuration(),
        changed.bytes(),
        &artifact,
    )?;
    let before = snapshot(&live)?;
    // When: both re-preparation from old gradients and adoption recheck the separate byte identity.
    let refused_phase = apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    );
    let refused = prepared.adopt(&mut live.engine, &mut live.optimizer);
    // Then: unchanged generation and optimizer bytes cannot disguise a changed parameter owner.
    assert!(matches!(
        refused_phase,
        Err(NativeOptimizerError::Engine(
            engine::EngineStateError::ParameterFingerprintMismatch
        ))
    ));
    assert!(matches!(
        refused,
        Err(NativeOptimizerError::Engine(
            engine::EngineStateError::ParameterFingerprintMismatch
        ))
    ));
    assert_eq!(snapshot(&live)?, before);
    Ok(())
}

#[test]
fn should_invalidate_existing_forward_authority_when_complete_pair_is_adopted()
-> Result<(), Box<dyn Error>> {
    // Given: real source gradients plus a later forward evaluation at the same parameter generation.
    let mut live = fixture(OptimizerVariant::AdamW32, false)?;
    let gradient = gradients(&mut live, 2.0, 0.5)?;
    let frozen = freeze(&live, true)?;
    let input = binary32(2.0)?;
    let target = binary32(0.5)?;
    let prediction = engine::forward(
        &mut live.engine,
        *live
            .configuration
            .workload_configuration()
            .ok_or("workload")?,
        &input.view()?,
        "before_commit",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    assert!(live.engine.activation_cache().is_some());
    // When: a byte-identical frozen optimizer transaction adopts its fresh generation.
    apply_native_optimizer(
        &mut live.engine,
        &mut live.optimizer,
        &live.configuration,
        &gradient,
        &frozen,
        &live.initialization_record,
    )?;
    // Then: successful adoption invalidates all pre-transaction forward authority even without byte changes.
    assert!(live.engine.activation_cache().is_none());
    assert!(matches!(
        engine::backward(
            &mut live.engine,
            &prediction,
            &engine::GraphTarget::MeanSquaredError(target.view()?),
            "before_commit"
        ),
        Err(engine::GraphExecutionError::Operator(
            crate::kernels::OperatorError::StaleOrMissingCache
        ))
    ));
    Ok(())
}
