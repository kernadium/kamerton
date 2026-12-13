//! Physical optimizer checkpoint adoption and failure-atomicity tests.

use std::{error::Error, io};

use kamerton_configuration::OptimizerVariant;
use kamerton_configuration::{
    OptimizerStateArtifact, OptimizerStateCompatibility, OptimizerStatePayloadIdentity,
    encode_optimizer_state_artifact,
};
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{
    TensorName, TensorPackResourceBudget, TensorRecord, decode_tensorpack, encode_tensorpack,
    tensorpack_sha256,
};

use super::*;
use crate::backend_adapter::training_configuration;
use crate::engine::{
    dump_state as dump_parameter_state, initialize_rocm_unregistered,
    load_state as load_parameter_state,
};
use crate::optimizer::OptimizerStateLoadError;
use crate::runner::{
    dump_optimizer_state,
    when_training_state_is_composed_tests::{forward_fixture, prepare_candidate},
};

#[rstest::rstest]
#[case::adamw(OptimizerVariant::AdamW32)]
#[case::q8(OptimizerVariant::HybridBlockwiseAdamW8Bit)]
fn should_restore_exact_nonzero_state_and_invalidate_cache_for_both_variants(
    #[case] variant: OptimizerVariant,
) -> Result<(), Box<dyn Error>> {
    // Given: a nonzero source checkpoint and a separate same-device runner with the matching
    // parameter generation but fresh optimizer state and a current forward cache.
    let configuration = training_configuration(variant)?;
    let source_engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut source = crate::test_support::training_state(configuration, source_engine)?;
    let candidate = prepare_candidate(&mut source, "optimizer-load-source-step")?;
    source.adopt_training_step(candidate)?;
    let resident_generation = source.engine().parameter_generation_id().clone();
    let parameter_dump = dump_parameter_state(source.engine())?;
    assert_ne!(
        parameter_dump.artifact().parameter_fingerprint(),
        &resident_generation
    );
    let optimizer_dump = dump_optimizer_state(&source)?;

    // And: the descriptor retains the resident transaction generation, not its fingerprint.
    forward_fixture(&mut source, "optimizer-load-source-cache")?;
    load_optimizer_state(&mut source, optimizer_dump.as_load_artifacts())?;
    assert!(source.activation_cache().is_none());
    assert_eq!(
        source.engine().parameter_generation_id(),
        &resident_generation
    );
    assert_eq!(dump_optimizer_state(&source)?, optimizer_dump);

    let configuration = training_configuration(variant)?;
    let mut target_engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    load_parameter_state(
        &mut target_engine,
        parameter_dump.bytes(),
        parameter_dump.artifact(),
    )?;
    let mut target = BurnTrainingState::new(
        configuration,
        target_engine,
        source.initialization_record.clone(),
        source.initialization_event_identity_sha256(),
    )?;
    forward_fixture(&mut target, "optimizer-load-replaced-cache")?;
    assert!(target.activation_cache().is_some());

    // When: the complete optimizer checkpoint authenticates and uploads privately.
    load_optimizer_state(&mut target, optimizer_dump.as_load_artifacts())?;

    // Then: exact state and continuity bytes replace the fresh state together, while the old
    // graph authority is invalidated only after success.
    assert!(target.activation_cache().is_none());
    assert_eq!(
        target.optimizer_state().cohort_ages().update_count_value(),
        1
    );
    assert_eq!(dump_optimizer_state(&target)?, optimizer_dump);
    Ok(())
}

#[test]
fn should_preserve_state_ledger_and_cache_when_authenticated_payload_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a live state/cache and an otherwise self-consistent checkpoint whose first binary32
    // moment contains a nonfinite value.
    let configuration = training_configuration(OptimizerVariant::AdamW32)?;
    let engine = initialize_rocm_unregistered(
        &configuration,
        &crate::test_support::initialization_input(0x123)?,
        0,
    )?;
    let mut state = crate::test_support::training_state(configuration, engine)?;
    let baseline = dump_optimizer_state(&state)?;
    forward_fixture(&mut state, "optimizer-load-preserved-cache")?;
    let changed_state = state_with_nonfinite_moment(baseline.state_tensorpack_bytes())?;
    let descriptor = descriptor_for(&state, &changed_state, baseline.neuron_reset_ledger_bytes())?;
    let descriptor_sha256 = sha256_hex(&descriptor);
    let artifacts = BurnOptimizerStateLoadArtifacts::new(
        &descriptor,
        &changed_state,
        baseline.neuron_reset_ledger_bytes(),
        u64::try_from(descriptor.len())?,
        &descriptor_sha256,
    );

    // When: optimizer-owned domain validation runs before any private upload or adoption.
    let observed = load_optimizer_state(&mut state, artifacts);

    // Then: the typed refusal leaves every live owner and the exact cache authority unchanged.
    assert!(matches!(
        observed,
        Err(BurnOptimizerStateLoadError::State(
            OptimizerStateLoadError::NonFiniteStateValue
        ))
    ));
    assert_eq!(dump_optimizer_state(&state)?, baseline);
    assert_eq!(
        state
            .activation_cache()
            .map(crate::BurnActivationCache::batch_identity),
        Some("optimizer-load-preserved-cache")
    );
    Ok(())
}

fn state_with_nonfinite_moment(bytes: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let records = decode_tensorpack(
        bytes,
        &tensorpack_sha256(bytes),
        TensorPackResourceBudget::new(u64::try_from(bytes.len())?, u32::MAX, u64::MAX),
    )?;
    let mut changed = Vec::new();
    changed.try_reserve_exact(records.len())?;
    let mut replaced = false;
    for record in records {
        let mut payload = record.payload().to_vec();
        if !replaced
            && record.data_type() == ElementDataType::Binary32
            && record.name().as_str().contains("first_moment")
        {
            payload[..4].copy_from_slice(&f32::NAN.to_bits().to_le_bytes());
            replaced = true;
        }
        changed.push(TensorRecord::new(
            TensorName::parse(record.name().as_str())?,
            record.data_type(),
            record.dimensions().to_vec(),
            payload,
        )?);
    }
    if !replaced {
        return Err(io::Error::other("fixture omitted a binary32 first moment").into());
    }
    Ok(encode_tensorpack(changed)?)
}

fn descriptor_for(
    state: &BurnTrainingState,
    state_bytes: &[u8],
    ledger_bytes: &[u8],
) -> Result<Vec<u8>, Box<dyn Error>> {
    let optimizer = state
        .configuration()
        .optimizer_configuration()
        .ok_or_else(|| io::Error::other("fixture omitted optimizer"))?;
    let state_sha256 = tensorpack_sha256(state_bytes);
    let ledger_sha256 = sha256_hex(ledger_bytes);
    let state_identity =
        OptimizerStatePayloadIdentity::new(u64::try_from(state_bytes.len())?, &state_sha256)?;
    let ledger_identity =
        OptimizerStatePayloadIdentity::new(u64::try_from(ledger_bytes.len())?, &ledger_sha256)?;
    let descriptor = OptimizerStateArtifact::new(
        state.configuration().configuration_sha256(),
        OptimizerStateCompatibility::derive(state.configuration())?,
        optimizer.optimizer_variant(),
        state.engine().parameter_generation_id().as_str(),
        state_identity,
        ledger_identity,
    )?;
    Ok(encode_optimizer_state_artifact(&descriptor)?)
}
