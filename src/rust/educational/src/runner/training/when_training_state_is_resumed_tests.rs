//! Existing native engine/optimizer boundaries composed into private test candidates.

use super::super::optimizer::optimizer_parameter_source::RegistryParameterSource;
use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, InitializationRecord, LossIdentity,
    OptimizerConfiguration, OptimizerVariant, ParameterShapePlan, WorkloadConfiguration,
    serialize_configuration,
};
use crate::engine::{self, InitializedEngine};
use crate::optimizer::{
    self, NeuronResetGenerationLedger, OptimizerStateAndLedger, OptimizerStateArtifactPayloads,
    OptimizerStateBindings,
};
use kamerton_contracts::v1::ArtifactReference;
use kamerton_cryptography::sha256_hex;
use std::error::Error;

pub(in crate::runner) struct SnapshotFixture {
    pub(in crate::runner) configuration: AdmittedConfiguration,
    pub(in crate::runner) engine: InitializedEngine,
    pub(in crate::runner) parameters: engine::EngineStateDump,
    pub(in crate::runner) optimizer: OptimizerStateAndLedger,
    pub(in crate::runner) state: OptimizerStateArtifactPayloads,
    pub(in crate::runner) initialization_record: InitializationRecord,
}

fn configuration(learning_rate: f64) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let base = AdmittedConfiguration::admit(
        crate::test_support::TRAINING,
        crate::test_support::TRAINING.len() as u64,
        &crate::test_support::TRAINING_SHA256,
    )?;
    let model = crate::test_support::model_configuration(1, 1, 1, 1, 1, true)?;
    let optimizer = OptimizerConfiguration::new(
        OptimizerVariant::AdamW32,
        learning_rate,
        0.9,
        0.999,
        1.0e-8,
        0.1,
    )?;
    let record = ConfigurationRecord::new(
        model,
        Some(optimizer),
        base.execution_configuration().clone(),
        None,
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

fn reference(name: &str, bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        "kamerton:tensorpack:1.0".into(),
        "application/vnd.kamerton.tensorpack.v1".into(),
        format!("{name}.tensorpack").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

fn fixture(seed: u64) -> Result<SnapshotFixture, Box<dyn Error>> {
    let configuration = configuration(0.01)?;
    fixture_with_configuration(seed, configuration)
}

pub(in crate::runner) fn fixture_with_configuration(
    seed: u64,
    configuration: AdmittedConfiguration,
) -> Result<SnapshotFixture, Box<dyn Error>> {
    let input = crate::test_support::initialization_input(seed)?;
    let engine = engine::initialize(&configuration, &input)?;
    let model = configuration.model_configuration();
    let parameters = engine::dump_state(&engine, model)?;
    let plan = ParameterShapePlan::new(model);
    let source = RegistryParameterSource::new(engine.parameter_registry());
    let state = optimizer::create_state(
        configuration.optimizer_configuration().ok_or("training")?,
        &plan,
        &source,
    )?;
    let bindings = OptimizerStateBindings::new(&plan, &configuration, &source)?;
    let tensorpack = optimizer::dump_state_tensorpack(&bindings, &state)?;
    let initialization_record = InitializationRecord::create(
        model,
        &input,
        reference("initial_parameters", parameters.bytes()),
        engine.parameter_generation_id(),
        Some(reference("initial_optimizer_state_tensorpack", &tensorpack)),
    )?;
    let optimizer = OptimizerStateAndLedger::new(
        state,
        NeuronResetGenerationLedger::root(&initialization_record.sha256()?)?,
    );
    let state = optimizer::dump_state(&bindings, &optimizer, &initialization_record)?;
    Ok(SnapshotFixture {
        configuration,
        engine,
        parameters,
        optimizer,
        state,
        initialization_record,
    })
}

// This is test-local orchestration, not a new public paired/process resume API.
fn prepare_private_pair(
    target: &AdmittedConfiguration,
    source: &SnapshotFixture,
    state: &OptimizerStateArtifactPayloads,
) -> Result<(InitializedEngine, OptimizerStateAndLedger), Box<dyn Error>> {
    let model = target.model_configuration();
    let mut candidate = engine::initialize(
        target,
        &crate::test_support::initialization_input(source.initialization_record.parameter_seed())?,
    )?;
    engine::load_state(
        &mut candidate,
        model,
        source.parameters.bytes(),
        source.parameters.artifact(),
    )?;
    let plan = ParameterShapePlan::new(model);
    let parameters = RegistryParameterSource::new(candidate.parameter_registry());
    let bindings = OptimizerStateBindings::new(&plan, target, &parameters)?;
    let optimizer = optimizer::load_state(
        &bindings,
        state,
        state.descriptor_bytes().len() as u64,
        &sha256_hex(state.descriptor_bytes()),
        &source.initialization_record,
    )?;
    Ok((candidate, optimizer))
}

fn continue_graph(engine: &mut InitializedEngine) -> Result<Vec<u32>, Box<dyn Error>> {
    let input = binary32(&[2.0], &[1, 1])?;
    let target = binary32(&[0.5], &[1, 1])?;
    let prediction = engine::forward(
        engine,
        WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?,
        &input.view()?,
        "continuation",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let result = engine::backward(
        engine,
        &prediction,
        &engine::GraphTarget::MeanSquaredError(target.view()?),
        "continuation",
    )?;
    let mut bits = result
        .loss()
        .values()
        .iter()
        .map(|value| value.to_bits())
        .collect::<Vec<_>>();
    for gradient in result.gradient_registry().entries() {
        bits.extend(
            gradient
                .tensor()
                .values()
                .iter()
                .map(|value| value.to_bits()),
        );
    }
    Ok(bits)
}

#[test]
fn should_match_real_registry_continuation_after_private_pair_admission()
-> Result<(), Box<dyn Error>> {
    // Given: an ordinary initialized real registry and optimizer snapshot plus compatible target policy.
    let mut source = fixture(0x123)?;
    let target = configuration(0.25)?;
    // When: existing native loaders prepare a private engine, then authenticate its matching optimizer state.
    let (mut resumed_engine, resumed_optimizer) =
        prepare_private_pair(&target, &source, &source.state)?;
    let plan = ParameterShapePlan::new(target.model_configuration());
    let parameters = RegistryParameterSource::new(resumed_engine.parameter_registry());
    let saved = optimizer::dump_state(
        &OptimizerStateBindings::new(&plan, &target, &parameters)?,
        &resumed_optimizer,
        &source.initialization_record,
    )?;
    // Then: resumed forward/loss/backward gradients match uninterrupted execution, with exact optimizer bytes.
    assert_eq!(saved, source.state);
    assert_eq!(
        engine::dump_state(&resumed_engine, target.model_configuration())?,
        source.parameters
    );
    assert_eq!(
        resumed_optimizer
            .optimizer_state()
            .source_state_configuration_sha256(),
        Some(source.configuration.configuration_sha256())
    );
    assert_eq!(
        continue_graph(&mut source.engine)?,
        continue_graph(&mut resumed_engine)?
    );
    Ok(())
}

#[test]
fn should_leave_live_engine_cache_and_optimizer_untouched_when_second_member_refuses()
-> Result<(), Box<dyn Error>> {
    // Given: an unrelated live owner/cache/state and a source snapshot with a corrupt optimizer payload.
    let mut live = fixture(0x456)?;
    let source = fixture(0x123)?;
    let input = binary32(&[2.0], &[1, 1])?;
    let retained_forward = engine::forward(
        &mut live.engine,
        WorkloadConfiguration::new(1, Some(LossIdentity::MeanSquaredError))?,
        &input.view()?,
        "live_batch",
        crate::kernels::EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let cache = live.engine.activation_cache().map(std::ptr::from_ref);
    let mut changed = source.state.state_tensorpack_bytes().to_vec();
    changed[0] ^= 1;
    let hostile = OptimizerStateArtifactPayloads::capture(
        source.state.descriptor_bytes(),
        &changed,
        source.state.neuron_reset_generation_ledger_bytes(),
    )?;
    // When: parameter admission succeeds privately but optimizer authentication refuses the pair.
    let result = prepare_private_pair(&configuration(0.25)?, &source, &hostile);
    // Then: no private half escapes and all live ownership/cache/optimizer identities remain exact.
    assert!(result.is_err());
    assert_eq!(
        engine::dump_state(&live.engine, live.configuration.model_configuration())?,
        live.parameters
    );
    assert_eq!(
        live.engine.activation_cache().map(std::ptr::from_ref),
        cache
    );
    let plan = ParameterShapePlan::new(live.configuration.model_configuration());
    let parameters = RegistryParameterSource::new(live.engine.parameter_registry());
    assert_eq!(
        optimizer::dump_state(
            &OptimizerStateBindings::new(&plan, &live.configuration, &parameters)?,
            &live.optimizer,
            &live.initialization_record
        )?,
        live.state
    );
    let target = binary32(&[0.5], &[1, 1])?;
    let retained = engine::backward(
        &mut live.engine,
        &retained_forward,
        &engine::GraphTarget::MeanSquaredError(target.view()?),
        "live_batch",
    )?;
    assert!(
        retained
            .loss()
            .values()
            .iter()
            .all(|value| value.is_finite())
    );
    Ok(())
}

fn binary32(
    values: &[f32],
    dimensions: &[u64],
) -> Result<crate::data_type::Tensor<f32>, Box<dyn Error>> {
    Ok(crate::data_type::Tensor::new(
        values.to_vec(),
        kamerton_contracts::v1::TensorShape::new(dimensions)?,
    )?)
}
