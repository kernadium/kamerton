//! Behavior tests for authenticated engine-owned parameter-state projection.

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use kamerton_tensorpack::{
    TensorName, TensorPackError, TensorPackResourceBudget, TensorRecord, decode_tensorpack,
    encode_tensorpack, tensorpack_sha256,
};

use super::{
    ActivationCache, EngineStateArtifact, EngineStateError, InitializedEngine,
    ParameterGenerationId, dump_state, forward, load_state,
};
use crate::configuration::{ModelConfiguration, ModelConfigurationValues, WorkloadConfiguration};
use crate::kernels::EducationalExecutionProfile;

use super::graph_execution::graph_test_support::binary32;

#[test]
fn should_adopt_complete_generation_and_invalidate_cache_when_state_authenticates()
-> Result<(), Box<dyn Error>> {
    // Given: two same-shape engines with distinct generations and live target forward authority.
    let target_configuration = configuration()?;
    let source_configuration = configuration()?;
    let mut target = initialized_engine(&target_configuration, 0)?;
    let source = initialized_engine(&source_configuration, 1)?;
    let input = binary32(&[2.0_f32], &[1, 1])?;
    let _forward_result = forward(
        &mut target,
        WorkloadConfiguration::new(1, None)?,
        &input.view()?,
        "batch_0",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let source_dump = dump_state(&source, &source_configuration)?;
    let source_generation = source.parameter_generation_id().to_owned();

    // When: the target authenticates and atomically adopts the complete source projection.
    load_state(
        &mut target,
        &target_configuration,
        source_dump.bytes(),
        source_dump.artifact(),
    )?;
    let observed_dump = dump_state(&target, &target_configuration)?;

    // Then: generation and bytes agree exactly and every prior execution authority is gone.
    assert_eq!(target.parameter_generation_id(), source_generation);
    assert!(target.activation_cache().is_none());
    assert!(target.forward_state.is_none());
    assert_eq!(observed_dump, source_dump);
    assert_eq!(target.model_configuration(), target_configuration);
    Ok(())
}

#[test]
fn should_invalidate_cache_when_loaded_generation_is_unchanged() -> Result<(), Box<dyn Error>> {
    // Given: one live engine, its own authenticated state, and an activation cache.
    let configuration = configuration()?;
    let mut engine = initialized_engine(&configuration, 0)?;
    let dump = dump_state(&engine, &configuration)?;
    let cache = ActivationCache::new(engine.parameter_registry(), "batch_0")?;
    engine.activation_cache = Some(cache);

    // When: the same parameter generation is loaded successfully.
    load_state(&mut engine, &configuration, dump.bytes(), dump.artifact())?;

    // Then: successful adoption invalidates caches by event, not by identity inequality.
    assert_eq!(
        engine.parameter_generation_id(),
        dump.artifact().parameter_generation_id().as_str()
    );
    assert!(engine.activation_cache().is_none());
    Ok(())
}

#[rstest::rstest]
#[case::same_inventory_different_semantics(1, 0.5)]
#[case::foreign_inventory(2, 1.0e-6)]
fn should_refuse_another_model_before_changing_owner_registry_or_cache(
    #[case] output_width: i32,
    #[case] epsilon: f64,
) -> Result<(), Box<dyn Error>> {
    // Given: a model-bound live owner and a separately valid but different model's artifact.
    let bound = configuration()?;
    let foreign = super::graph_execution::graph_test_support::model(true, output_width, epsilon)?;
    let mut live = initialized_engine(&bound, 0)?;
    let input = binary32(&[2.0], &[1, 1])?;
    let _ = forward(
        &mut live,
        WorkloadConfiguration::new(1, None)?,
        &input.view()?,
        "bound_batch",
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let before = dump_state(&live, &bound)?;
    let cache = live.activation_cache().map(std::ptr::from_ref);
    let source = initialized_engine(&foreign, 1)?;
    let foreign_dump = dump_state(&source, &foreign)?;
    // When: a load or dump supplies foreign model authority to the existing owner.
    let loaded = load_state(
        &mut live,
        &foreign,
        foreign_dump.bytes(),
        foreign_dump.artifact(),
    );
    let dumped = dump_state(&live, &foreign);
    // Then: both refuse before mutation; bound semantics and retained execution authority survive.
    assert_eq!(loaded, Err(EngineStateError::ModelConfigurationMismatch));
    assert_eq!(dumped, Err(EngineStateError::ModelConfigurationMismatch));
    assert_eq!(dump_state(&live, &bound)?, before);
    assert_eq!(live.model_configuration(), bound);
    assert_eq!(live.activation_cache().map(std::ptr::from_ref), cache);
    assert!(live.forward_state.is_some());
    Ok(())
}

struct CachedStateDump {
    configuration: ModelConfiguration,
    engine: InitializedEngine,
    dump: super::EngineStateDump,
    initial_generation: String,
}

fn dumped_cached_state() -> Result<CachedStateDump, Box<dyn Error>> {
    let configuration = configuration()?;
    let mut engine = initialized_engine(&configuration, 0)?;
    let cache = ActivationCache::new(engine.parameter_registry(), "batch_0")?;
    engine.activation_cache = Some(cache);
    let dump = dump_state(&engine, &configuration)?;
    let initial_generation = engine.parameter_generation_id().to_owned();
    Ok(CachedStateDump {
        configuration,
        engine,
        dump,
        initial_generation,
    })
}

#[test]
fn should_preserve_engine_when_declared_extent_refuses_before_digest() -> Result<(), Box<dyn Error>>
{
    // Given: valid state bytes whose metadata has both a wrong extent and a wrong digest.
    let CachedStateDump {
        configuration,
        mut engine,
        dump,
        initial_generation,
    } = dumped_cached_state()?;
    let artifact = EngineStateArtifact::new(
        dump.artifact().byte_count() + 1,
        "0".repeat(64),
        dump.artifact().parameter_generation_id().clone(),
        dump.artifact().parameter_fingerprint_sha256(),
    )?;

    // When: load evaluates the typed boundary in its declared refusal order.
    let observed = load_state(&mut engine, &configuration, dump.bytes(), &artifact);

    // Then: extent wins before digest and neither registry nor cache changes.
    assert_eq!(
        observed,
        Err(EngineStateError::ArtifactByteCountMismatch {
            declared: artifact.byte_count(),
            actual: dump.artifact().byte_count(),
        })
    );
    assert_eq!(engine.parameter_generation_id(), initial_generation);
    assert_eq!(
        engine
            .activation_cache()
            .map(ActivationCache::batch_identity),
        Some("batch_0")
    );
    Ok(())
}

#[test]
fn should_preserve_engine_when_parameter_fingerprint_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: canonical bytes and digest paired with a different valid content fingerprint.
    let CachedStateDump {
        configuration,
        mut engine,
        dump,
        initial_generation,
    } = dumped_cached_state()?;
    let artifact = EngineStateArtifact::new(
        dump.artifact().byte_count(),
        dump.artifact().sha256(),
        dump.artifact().parameter_generation_id().clone(),
        "0".repeat(64),
    )?;

    // When: load recomputes the fingerprint after complete TensorPack validation.
    let observed = load_state(&mut engine, &configuration, dump.bytes(), &artifact);

    // Then: fingerprint mismatch is typed and no live state is disturbed.
    assert_eq!(
        observed,
        Err(EngineStateError::ParameterFingerprintMismatch)
    );
    assert_eq!(engine.parameter_generation_id(), initial_generation);
    assert_eq!(
        engine
            .activation_cache()
            .map(ActivationCache::batch_identity),
        Some("batch_0")
    );
    Ok(())
}

#[test]
fn should_preserve_engine_when_authenticated_inventory_uses_wrong_data_type()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated canonical TensorPack bytes with one same-width non-binary32 record.
    let configuration = configuration()?;
    let mut engine = initialized_engine(&configuration, 0)?;
    let dump = dump_state(&engine, &configuration)?;
    let initial_generation = engine.parameter_generation_id().to_owned();
    let records = decode_tensorpack(
        dump.bytes(),
        dump.artifact().sha256(),
        TensorPackResourceBudget::new(u64::MAX, u32::MAX, u64::MAX),
    )?;
    let bytes = encode_tensorpack(with_wrong_first_data_type(&records)?)?;
    let artifact = EngineStateArtifact::new(
        u64::try_from(bytes.len())?,
        tensorpack_sha256(&bytes),
        dump.artifact().parameter_generation_id().clone(),
        dump.artifact().parameter_fingerprint_sha256(),
    )?;

    // When: load authenticates the file and then checks the configuration-owned inventory.
    let observed = load_state(&mut engine, &configuration, &bytes, &artifact);

    // Then: inventory mismatch is typed and the current generation remains live.
    assert_eq!(observed, Err(EngineStateError::ParameterInventoryMismatch));
    assert_eq!(engine.parameter_generation_id(), initial_generation);
    Ok(())
}

#[test]
fn should_refuse_identity_when_parameter_generation_is_not_lowercase_sha256() {
    // Given: uppercase hexadecimal with the correct nominal length.

    // When: an external generation identity is parsed.
    let observed = ParameterGenerationId::parse("A".repeat(64));

    // Then: noncanonical spelling is rejected before it can enter an artifact.
    assert!(observed.is_err());
}

fn configuration() -> Result<ModelConfiguration, Box<dyn Error>> {
    Ok(ModelConfiguration::new(ModelConfigurationValues {
        input_width: 1,
        model_width: 1,
        intermediate_width: 1,
        block_count: 1,
        output_width: 1,
        output_bias: true,
        rms_epsilon: 1.0e-6,
    })?)
}

fn initialized_engine(
    configuration: &ModelConfiguration,
    seed: u64,
) -> Result<InitializedEngine, Box<dyn Error>> {
    Ok(InitializedEngine {
        parameter_registry: super::initialization::initialize_parameters(configuration, seed)?,
        activation_cache: None,
        model_configuration: *configuration,
        forward_state: None,
    })
}

fn with_wrong_first_data_type(
    records: &[TensorRecord],
) -> Result<Vec<TensorRecord>, TensorPackError> {
    records
        .iter()
        .enumerate()
        .map(|(index, record)| {
            TensorRecord::new(
                TensorName::parse(record.name().as_str())?,
                if index == 0 {
                    ElementDataType::Unsigned32
                } else {
                    record.data_type()
                },
                record.dimensions().to_vec(),
                record.payload().to_vec(),
            )
        })
        .collect()
}
