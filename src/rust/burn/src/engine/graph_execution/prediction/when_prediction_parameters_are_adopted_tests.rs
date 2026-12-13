//! Actual typed adoption boundaries, with malformed and stale authorities kept independent.

use super::when_resident_prediction_is_executed_tests::engine;
use super::{BurnResidentPredictionError, BurnResidentPredictionOwner};
use crate::engine::{
    BurnEngineStateArtifact, BurnEngineStateError, BurnGraphForwardResult,
    BurnParameterInitializationError, BurnParameterRegistry, InitializedBurnEngine, dump_state,
    registry::HostParameter,
};
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::sha256_hex;
use std::error::Error;

fn bits(output: &BurnGraphForwardResult) -> Vec<u32> {
    output
        .output_values()
        .iter()
        .map(|value| value.to_bits())
        .collect()
}

#[rstest::rstest]
fn should_adopt_complete_compute_views_when_a_new_generation_is_authenticated(
    #[values("bf16", "fp32")] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: two independent loaded generations and the replacement's ordinary prediction.
    let mut owner = BurnResidentPredictionOwner::new(engine(dtype, true, 7)?)?;
    let source = engine(dtype, true, 9)?;
    let replacement = dump_state(&source)?;
    let shape = TensorShape::new(&[2, 2])?;
    let previous = owner.predict(&shape, &[0.25; 4], "before")?;
    let mut fresh = BurnResidentPredictionOwner::new(source)?;
    let expected = fresh.predict(&shape, &[0.25; 4], "fresh")?;
    // When: the public loaded owner authenticates and adopts the complete replacement.
    owner.adopt_parameters(replacement.bytes(), replacement.artifact())?;
    let next = owner.predict(&shape, &[0.25; 4], "after")?;
    // Then: the new compute views reproduce fresh construction, not the old generation.
    assert_eq!(bits(&next), bits(&expected));
    assert_ne!(bits(&previous), bits(&next));
    assert_eq!(
        owner.engine.parameter_generation_id(),
        replacement.artifact().parameter_generation_id()
    );
    assert!(owner.engine.activation_cache().is_none());
    Ok(())
}

fn with_bias(dtype: &str, bias: f32) -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let mut source = engine(dtype, true, 7)?;
    let plan = kamerton_configuration::ParameterShapePlan::new(&source.model_configuration);
    let mut parameters = Vec::new();
    for ordinal in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(ordinal)?;
        let entry = source
            .parameter_registry
            .get(descriptor.canonical_name())
            .ok_or("missing parameter")?;
        let data = if let Some(tensor) = entry.rank_one_tensor() {
            tensor.clone().without_autodiff().into_data()
        } else if let Some(tensor) = entry.rank_two_tensor() {
            tensor.clone().without_autodiff().into_data()
        } else {
            return Err("unsupported parameter rank".into());
        };
        let mut values = data.as_slice::<f32>()?.to_vec();
        if descriptor.canonical_name() == "output_projection.bias" {
            values.fill(bias);
        }
        parameters.push(HostParameter::new(descriptor, values)?);
    }
    source.parameter_registry = BurnParameterRegistry::upload(&source.device, parameters)?;
    Ok(source)
}

#[rstest::rstest]
fn should_replace_prepared_bias_when_only_the_master_bias_changes(
    #[values("bf16", "fp32")] dtype: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: identical matrices/scales and independently authenticated changed master bias.
    let mut owner = BurnResidentPredictionOwner::new(engine(dtype, true, 7)?)?;
    let source = with_bias(dtype, 0.333_333_34)?;
    let replacement = dump_state(&source)?;
    let mut fresh = BurnResidentPredictionOwner::new(source)?;
    let shape = TensorShape::new(&[2, 2])?;
    let previous = owner.predict(&shape, &[0.0; 4], "old-bias")?;
    let expected = fresh.predict(&shape, &[0.0; 4], "fresh-bias")?;
    // When: the public adoption replaces this generation's prepared compute parameters.
    owner.adopt_parameters(replacement.bytes(), replacement.artifact())?;
    let next = owner.predict(&shape, &[0.0; 4], "adopted-bias")?;
    // Then: stale zero bias cannot pass, even when every matrix and scale is unchanged.
    assert_eq!(bits(&next), bits(&expected));
    assert_ne!(bits(&previous), bits(&next));
    Ok(())
}

#[test]
fn should_preserve_live_predictions_when_authenticated_new_tensorpack_is_malformed()
-> Result<(), Box<dyn Error>> {
    // Given: distinct lawful generation authority and matching extent/hash for malformed bytes.
    let mut owner = BurnResidentPredictionOwner::new(engine("bf16", true, 7)?)?;
    let replacement = dump_state(&engine("bf16", true, 9)?)?;
    let bytes = [0_u8];
    let artifact = BurnEngineStateArtifact::new(
        bytes.len() as u64,
        sha256_hex(&bytes),
        replacement.artifact().parameter_generation_id().clone(),
        replacement.artifact().parameter_fingerprint().clone(),
    )?;
    assert_ne!(
        owner.engine.parameter_generation_id(),
        artifact.parameter_generation_id()
    );
    let shape = TensorShape::new(&[2, 2])?;
    let previous = owner.predict(&shape, &[0.25; 4], "before-malformed")?;
    let generation = owner.engine.parameter_generation_id().clone();
    // When: adoption reaches the actual TensorPack decoder, not same-generation refusal.
    let observed = owner.adopt_parameters(&bytes, &artifact);
    // Then: the precise parser cause is retained and no partial replacement becomes live.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::State(
            BurnEngineStateError::TensorPack(_)
        ))
    ));
    assert_eq!(
        bits(&owner.predict(&shape, &[0.25; 4], "after-malformed")?),
        bits(&previous)
    );
    assert_eq!(owner.engine.parameter_generation_id(), &generation);
    Ok(())
}

#[test]
fn should_keep_the_live_owner_when_the_same_generation_is_supplied_again()
-> Result<(), Box<dyn Error>> {
    // Given: a completely valid checkpoint of this exact live generation.
    let mut owner = BurnResidentPredictionOwner::new(engine("bf16", true, 7)?)?;
    let same = dump_state(&owner.engine)?;
    let shape = TensorShape::new(&[2, 2])?;
    let previous = owner.predict(&shape, &[0.25; 4], "before-stale")?;
    // When: callers request a redundant adoption with otherwise valid parameter bytes.
    let observed = owner.adopt_parameters(same.bytes(), same.artifact());
    // Then: this independent authority refusal leaves the prepared prediction unchanged.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::RepeatedGeneration)
    ));
    assert_eq!(
        bits(&owner.predict(&shape, &[0.25; 4], "after-stale")?),
        bits(&previous)
    );
    Ok(())
}

fn overflowing_engine() -> Result<InitializedBurnEngine, Box<dyn Error>> {
    let mut source = engine("bf16", true, 9)?;
    let plan = kamerton_configuration::ParameterShapePlan::new(&source.model_configuration);
    let mut values = Vec::new();
    for ordinal in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(ordinal)?;
        let count = usize::try_from(descriptor.shape().element_count())?;
        values.push(HostParameter::new(descriptor, vec![f32::MAX; count])?);
    }
    source.parameter_registry = BurnParameterRegistry::upload(&source.device, values)?;
    Ok(source)
}

#[test]
fn should_refuse_initial_preparation_when_finite_masters_overflow_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: finite FP32 masters whose selected BF16 compute store overflows.
    let source = overflowing_engine()?;
    // When: prediction construction performs the actual selected-store preparation.
    let observed = BurnResidentPredictionOwner::new(source);
    // Then: a typed nonfinite preparation refusal survives without a partial owner.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::Preparation(
            BurnParameterInitializationError::NonFiniteValue,
        ))
    ));
    Ok(())
}

#[test]
fn should_keep_live_weights_when_new_finite_masters_overflow_the_compute_store()
-> Result<(), Box<dyn Error>> {
    // Given: one live owner and a valid new FP32 checkpoint that overflows selected BF16.
    let replacement = dump_state(&overflowing_engine()?)?;
    let mut owner = BurnResidentPredictionOwner::new(engine("bf16", true, 7)?)?;
    let shape = TensorShape::new(&[2, 2])?;
    let previous = owner.predict(&shape, &[0.25; 4], "before-overflow")?;
    let generation = owner.engine.parameter_generation_id().clone();
    // When: the candidate compute preparation fails before atomic adoption.
    let observed = owner.adopt_parameters(replacement.bytes(), replacement.artifact());
    // Then: the typed cause remains nonfinite and old live predictions remain unchanged.
    assert!(matches!(
        observed,
        Err(BurnResidentPredictionError::Preparation(
            BurnParameterInitializationError::NonFiniteValue,
        ))
    ));
    assert_eq!(
        bits(&owner.predict(&shape, &[0.25; 4], "after-overflow")?),
        bits(&previous)
    );
    assert_eq!(owner.engine.parameter_generation_id(), &generation);
    Ok(())
}
