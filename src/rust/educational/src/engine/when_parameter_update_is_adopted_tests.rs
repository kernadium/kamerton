//! Engine-owned private staging refuses partial or false transaction candidates.

use rstest::rstest;
use std::error::Error;

use super::graph_execution::graph_test_support::{engine, model};
use super::{
    ActivationCache, EngineStateError, ParameterGenerationId, ParameterUpdate, dump_state,
};

#[test]
fn should_preserve_owner_and_cache_when_last_candidate_parameter_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: complete source storage and a staged candidate with its final value invalid.
    let mut live = engine(model(true, 1, 1.0e-6)?)?;
    live.activation_cache = Some(ActivationCache::new(live.parameter_registry(), "retained")?);
    let cache = live.activation_cache().map(std::ptr::from_ref);
    let before = dump_state(&live, &live.model_configuration())?;
    let mut values = live
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.values().to_vec())
        .collect::<Vec<_>>();
    *values
        .last_mut()
        .and_then(|entry| entry.last_mut())
        .ok_or("last parameter")? = f32::NAN;
    // When: complete candidate materialization reaches that final parameter.
    let refused =
        ParameterUpdate::prepare(&live, ParameterGenerationId::parse("a".repeat(64))?, values);
    // Then: no partial registry or generation is adopted and existing cache authority is retained.
    assert!(matches!(
        refused,
        Err(EngineStateError::ParameterMaterialization(
            super::ParameterInitializationError::NonFiniteValue
        ))
    ));
    assert_eq!(dump_state(&live, &live.model_configuration())?, before);
    assert_eq!(live.activation_cache().map(std::ptr::from_ref), cache);
    Ok(())
}

#[rstest]
#[case::reused_source(false)]
#[case::recomputed_fingerprint(true)]
fn should_refuse_nontransaction_identity_before_candidate_can_be_adopted(
    #[case] fingerprint: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a later source generation whose exact parameter fingerprint remains separate.
    let mut live = engine(model(true, 1, 1.0e-6)?)?;
    let values = || {
        live.parameter_registry()
            .entries()
            .iter()
            .map(|entry| entry.values().to_vec())
            .collect::<Vec<_>>()
    };
    let staged = ParameterUpdate::prepare(
        &live,
        ParameterGenerationId::parse("a".repeat(64))?,
        values(),
    )?;
    staged.adopt(&mut live)?;
    let before = dump_state(&live, &live.model_configuration())?;
    let generation = if fingerprint {
        live.parameter_registry().parameter_fingerprint_sha256()
    } else {
        live.parameter_generation_id()
    };
    let values = live
        .parameter_registry()
        .entries()
        .iter()
        .map(|entry| entry.values().to_vec())
        .collect::<Vec<_>>();
    // When: the next candidate presents a byte hash or repeats its source transaction generation.
    let refused =
        ParameterUpdate::prepare(&live, ParameterGenerationId::parse(generation)?, values);
    // Then: neither forbidden identity can become the next committed generation.
    assert!(matches!(
        refused,
        Err(EngineStateError::ParameterGenerationMismatch)
    ));
    assert_eq!(dump_state(&live, &live.model_configuration())?, before);
    Ok(())
}
