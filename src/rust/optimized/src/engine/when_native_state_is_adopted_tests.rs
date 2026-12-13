//! Native continuation, cache joins, and atomic host-state adoption controls.

use super::test_support::{Fixture, engine, initialization, reference};
use super::{CacheAuthority, ComputeProfile, EngineError, Target};
use std::error::Error;

#[test]
fn should_adopt_exact_bias_update_and_refuse_stale_gradients_when_optimizer_is_applied()
-> Result<(), Box<dyn Error>> {
    // Given: generation-bound gradients and the exact initialization lineage.
    let mut engine = engine(Fixture::tiny(ComputeProfile::Binary32)?)?;
    let initialization = initialization(&engine)?;
    let mut state = engine.initialize_optimizer(&initialization)?;
    let generation = engine.parameters.registry.generation_id().to_owned();
    engine.forward(vec![0.0; 4], 2, "batch")?;
    let backward = engine.backward(Target::MeanSquaredError(&[0.0; 4]), "batch")?;
    let plan = kamerton_configuration::ParameterShapePlan::new(&engine.model());
    let freeze = kamerton_host_optimizer::OptimizerFreezeSelection::new(&plan, &[])?;

    // When: the native result is applied through the shared host mechanism.
    engine.apply_optimizer(&mut state, backward.gradients(), &freeze, &initialization)?;

    // Then: the analytical binary-fraction update is exact and reapplication cannot mutate owners.
    assert_ne!(engine.parameters.registry.generation_id(), generation);
    assert_eq!(
        engine
            .parameters
            .registry
            .entries()
            .last()
            .map(|entry| entry.values()),
        Some([0.4375_f32; 2].as_slice())
    );
    assert_eq!(state.optimizer_state().cohort_ages().update_count(), 1);
    assert_eq!(
        engine.compute_bias.as_deref(),
        Some([0.4375_f32; 2].as_slice())
    );
    let before = engine.parameters.dump()?.into_parts();
    let optimizer = engine.dump_optimizer(&state, &initialization)?;
    let stale = engine.apply_optimizer(&mut state, backward.gradients(), &freeze, &initialization);
    assert!(matches!(
        stale,
        Err(crate::runner::CompositionError::Authority)
    ));
    assert_eq!(engine.parameters.dump()?.into_parts(), before);
    assert_eq!(engine.dump_optimizer(&state, &initialization)?, optimizer);
    Ok(())
}

#[test]
fn should_restore_actual_stores_without_forward_and_match_gradients_when_cache_is_authenticated()
-> Result<(), Box<dyn Error>> {
    // Given: actual BF16 cache bytes and the original pre-rounding input reference.
    let mut source = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    source.forward(vec![0.1; 4], 2, "batch")?;
    let cache = source.dump_cache()?;
    let identity = &source
        .forward_state()
        .ok_or(EngineError::ForwardState)?
        .input_identity;
    let input = kamerton_contracts::v1::ArtifactReference::new(
        "input".into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        "input.tpk".into(),
        identity.byte_count.to_string().into(),
        identity.sha256.clone().into(),
    );
    let mut restored = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    let foreign_cache = cache_with_other_projection_arithmetic(&cache)?;
    let foreign_result = restored.restore_cache(
        &foreign_cache,
        CacheAuthority {
            byte_count: foreign_cache.len() as u64,
            sha256: &kamerton_cryptography::sha256_hex(&foreign_cache),
            batch_identity: "batch",
            original_input: &input,
        },
    );
    assert!(matches!(foreign_result, Err(EngineError::Authority)));
    assert!(restored.forward_state().is_none());

    // When: a fresh native owner restores solely from exact authenticated stored cache tensors.
    restored.restore_cache(
        &cache,
        CacheAuthority {
            byte_count: cache.len() as u64,
            sha256: &kamerton_cryptography::sha256_hex(&cache),
            batch_identity: "batch",
            original_input: &input,
        },
    )?;
    let live = source.backward(Target::MeanSquaredError(&[0.25; 4]), "batch")?;
    let resumed = restored.backward(Target::MeanSquaredError(&[0.25; 4]), "batch")?;

    // Then: actual typed stores, loss, and gradients match without a recreated forward.
    assert_eq!(live.loss().to_bits(), resumed.loss().to_bits());
    assert_eq!(live.gradients.values, resumed.gradients.values);
    assert_eq!(
        live.input_gradient().record("backward_output")?,
        resumed.input_gradient().record("backward_output")?
    );
    Ok(())
}

fn cache_with_other_projection_arithmetic(cache: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    use kamerton_tensorpack::{TensorPackResourceBudget, decode_tensorpack, encode_tensorpack};
    let extent = cache.len() as u64;
    let mut records = decode_tensorpack(
        cache,
        &kamerton_cryptography::sha256_hex(cache),
        TensorPackResourceBudget::new(extent, 1024, extent),
    )?;
    let key = "metadata.projection_contraction_route";
    let record = records
        .iter_mut()
        .find(|record| record.name().as_str() == key)
        .ok_or(EngineError::Authority)?;
    let fused = "ascending_k_fused_multiply_add_output_lanes";
    let separate = "ascending_k_separate_output_lanes";
    let (local, other) = if cfg!(target_arch = "wasm32") {
        (separate, fused)
    } else {
        (fused, separate)
    };
    assert_eq!(record.payload(), local.as_bytes());
    *record = super::cache_codec::metadata(key, other.as_bytes())?;
    Ok(encode_tensorpack(records)?)
}

#[test]
fn should_refuse_false_raw_input_join_without_authority_when_cache_is_restored()
-> Result<(), Box<dyn Error>> {
    // Given: valid native cache bytes but a substituted pre-compute input identity.
    let mut source = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;
    source.forward(vec![0.1; 4], 2, "batch")?;
    let cache = source.dump_cache()?;
    let foreign = reference("input", b"foreign raw bytes");
    let mut destination = engine(Fixture::tiny(ComputeProfile::BFloat16)?)?;

    // When: transport joins that false producer input to the otherwise exact cache digest.
    let result = destination.restore_cache(
        &cache,
        CacheAuthority {
            byte_count: cache.len() as u64,
            sha256: &kamerton_cryptography::sha256_hex(&cache),
            batch_identity: "batch",
            original_input: &foreign,
        },
    );

    // Then: no native activation authority is installed.
    assert!(matches!(result, Err(EngineError::Authority)));
    assert!(destination.forward_state().is_none());
    Ok(())
}

#[test]
fn should_invalidate_authority_even_for_identical_generation_when_parameters_are_loaded()
-> Result<(), Box<dyn Error>> {
    // Given: a current graph owner and its byte-identical complete state.
    let mut engine = engine(Fixture::tiny(ComputeProfile::Binary32)?)?;
    engine.forward(vec![0.0; 4], 2, "batch")?;
    let dump = engine.parameters.dump()?;
    let model = engine.model();
    // Plant stale prepared values while preserving the authenticated master generation.
    engine.compute_bias = Some(vec![-1.0; 2]);
    let _setup_reads = super::parameters::take_bias_reads();

    // When: exact saved parameters are independently authenticated and adopted.
    engine.load_parameters(&model, dump.bytes(), dump.artifact())?;

    // Then: successful adoption invalidates by event, not merely a changed generation identity.
    assert_eq!(
        engine.parameters.registry.generation_id(),
        dump.artifact().parameter_generation_id().as_str()
    );
    assert!(engine.forward_state().is_none());
    assert_eq!(super::parameters::take_bias_reads(), 2);
    assert_eq!(
        engine.compute_bias.as_deref(),
        Some([0.5_f32; 2].as_slice())
    );
    Ok(())
}

#[test]
fn should_refuse_colliding_mutated_generation_across_non_dump_fingerprint_readers()
-> Result<(), Box<dyn Error>> {
    // Given: a mutated parameter generation whose generation id equals its own content fingerprint.
    let source = engine(Fixture::tiny(ComputeProfile::Binary32)?)?;
    let plan = kamerton_configuration::ParameterShapePlan::new(&source.model());
    let mut mutated_values: Vec<Vec<f32>> = source
        .parameters
        .registry
        .entries()
        .iter()
        .map(|entry| entry.values().to_vec())
        .collect();
    mutated_values[0][0] += 0.25_f32;
    let probe_entries = mutated_values
        .iter()
        .enumerate()
        .map(|(index, values)| {
            kamerton_host_parameters::ParameterRegistryEntry::new(
                plan.descriptor(index as u64)?,
                values.clone(),
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let colliding_fingerprint = kamerton_host_parameters::ParameterRegistry::new(probe_entries)
        .parameter_fingerprint_sha256()
        .to_owned();
    assert_ne!(
        colliding_fingerprint,
        source.parameters.registry.generation_id()
    );
    let colliding_generation =
        kamerton_host_parameters::ParameterGenerationId::parse(colliding_fingerprint.clone())?;
    let colliding_parameters = source
        .parameters
        .next(colliding_generation, mutated_values)?;
    let mut colliding_engine =
        super::test_support::portable_engine(colliding_parameters, source.configuration, 1)?;
    colliding_engine.forward(vec![0.0; 4], 2, "batch")?;
    let payload_ref = reference("gradient_snapshot", b"unused");
    let input_ref = reference("input", b"unused");
    let target_ref = reference("target", b"unused");

    // When: dump and non-dump readers (dump_cache and capture_gradients) inspect the fingerprint.
    let accessor_result = colliding_engine.parameters().verified_fingerprint_sha256();
    let dump_result = colliding_engine.parameters().dump();
    let cache_result = colliding_engine.dump_cache();
    let gradient_result = colliding_engine.capture_gradients(
        b"unused",
        super::GradientAuthority {
            configuration_sha256: colliding_engine.configuration().configuration_sha256(),
            generation: &colliding_fingerprint,
            fingerprint: &colliding_fingerprint,
            payload: &payload_ref,
            input: &input_ref,
            target: &target_ref,
            batch_identity: "batch",
        },
    );

    // Then: every reader refuses the colliding mutated generation with EngineError::Authority.
    assert!(matches!(accessor_result, Err(EngineError::Authority)));
    assert!(matches!(dump_result, Err(EngineError::Authority)));
    assert!(matches!(cache_result, Err(EngineError::Authority)));
    assert!(matches!(gradient_result, Err(EngineError::Authority)));
    Ok(())
}
