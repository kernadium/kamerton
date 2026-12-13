//! Explicit non-golden native unit fixtures; no producer or qualification evidence is synthesized.

use super::{BackwardResult, ComputeProfile, Engine, EngineError, Parameters};
use kamerton_configuration::*;
use kamerton_contracts::v1::ArtifactReference;
use kamerton_cryptography::sha256_hex;
use kamerton_host_parameters::{ParameterRegistry, ParameterRegistryEntry};
use kamerton_host_runner::parameter_adapters::RegistryParameterSource;

fn gradient_bits(values: &[Vec<f32>]) -> Vec<Vec<u32>> {
    values
        .iter()
        .map(|parameter| parameter.iter().map(|value| value.to_bits()).collect())
        .collect()
}

/// Whether two backward results agree in every loss, input-gradient and parameter-gradient bit;
/// a positive control uses it where a mismatch is the expected outcome.
pub(super) fn backward_bits_match(
    expected: &BackwardResult,
    actual: &BackwardResult,
) -> Result<bool, EngineError> {
    Ok(expected.loss().to_bits() == actual.loss().to_bits()
        && expected.input_gradient().record("input_gradient")?
            == actual.input_gradient().record("input_gradient")?
        && gradient_bits(&expected.gradients.values) == gradient_bits(&actual.gradients.values))
}

pub(super) fn assert_backward_bits(
    expected: &BackwardResult,
    actual: &BackwardResult,
) -> Result<(), EngineError> {
    assert_eq!(expected.loss().to_bits(), actual.loss().to_bits());
    assert_eq!(
        expected.input_gradient().record("input_gradient")?,
        actual.input_gradient().record("input_gradient")?
    );
    assert_eq!(
        gradient_bits(&expected.gradients.values),
        gradient_bits(&actual.gradients.values)
    );
    Ok(())
}

pub(super) struct Fixture {
    pub(super) model: ModelConfiguration,
    pub(super) profile: ComputeProfile,
    pub(super) batch: Option<usize>,
    pub(super) loss: LossIdentity,
    pub(super) variant: OptimizerVariant,
    pub(super) workers: usize,
    pub(super) matrix_value: f32,
    pub(super) varied_parameters: bool,
}

impl Fixture {
    pub(super) fn tiny(profile: ComputeProfile) -> Result<Self, EngineError> {
        Ok(Self {
            model: ModelConfiguration::new(ModelConfigurationValues {
                input_width: 2,
                model_width: 2,
                intermediate_width: 3,
                block_count: 1,
                output_width: 2,
                output_bias: true,
                rms_epsilon: 1.0,
            })?,
            profile,
            batch: Some(2),
            loss: LossIdentity::MeanSquaredError,
            variant: OptimizerVariant::AdamW32,
            workers: 1,
            matrix_value: 0.0,
            varied_parameters: false,
        })
    }
}

pub(super) fn engine(fixture: Fixture) -> Result<Engine, EngineError> {
    let execution = super::offered_executions()?
        [usize::from(fixture.profile == ComputeProfile::Binary32)]
    .clone();
    // Exact binary fractions make the bias-only AdamW control analytically bit-exact.
    let policy = OptimizerConfiguration::new(fixture.variant, 0.125, 0.0, 0.0, 0.5, 0.0)?;
    let workload = fixture
        .batch
        .map(|batch| WorkloadConfiguration::new(batch as i32, Some(fixture.loss)))
        .transpose()?;
    let record = ConfigurationRecord::new(fixture.model, Some(policy), execution, workload);
    let bytes = serialize_configuration(&record)?;
    let configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
    let plan = ParameterShapePlan::new(&fixture.model);
    let mut entries = Vec::new();
    for index in 0..plan.parameter_count() {
        let descriptor = plan.descriptor(index)?;
        let value = match descriptor.kind() {
            ParameterKind::MatrixWeight => fixture.matrix_value,
            ParameterKind::NormalizationScale => 1.0,
            ParameterKind::Bias => 0.5,
        };
        let values = (0..descriptor.shape().element_count() as usize)
            .map(|element| {
                if fixture.varied_parameters {
                    // Checking-only, nonuniform exact fractions distinguish parameter,
                    // output-column and tail addressing without changing other fixtures.
                    let variation = ((index * 7 + element as u64 * 13) % 31) as f32 - 15.0;
                    value + variation / 256.0
                } else {
                    value
                }
            })
            .collect();
        entries.push(ParameterRegistryEntry::new(descriptor, values)?);
    }
    let parameters = Parameters::from_registry(fixture.model, ParameterRegistry::new(entries))?;
    portable_engine(parameters, configuration, fixture.workers)
}

/// Composes an engine with the runner's portable scheduling, as `runner::compose_engine` does,
/// for tests that build their own configuration; zero workers refuse before any pool starts.
pub(super) fn portable_engine(
    parameters: Parameters,
    configuration: AdmittedConfiguration,
    workers: usize,
) -> Result<Engine, EngineError> {
    if workers == 0 {
        return Err(EngineError::Execution);
    }
    let execution = crate::runner::portable_execution(workers, super::MINIMUM_WORK_PER_WORKER)?;
    Engine::new_with_execution(parameters, configuration, execution)
}

pub(super) fn initialization(
    engine: &Engine,
) -> Result<InitializationRecord, crate::runner::CompositionError> {
    let input_bytes = br#"{"parameter_seed":"0x0000000000000007"}"#;
    let input = AuthenticatedInitializationInput::admit(
        input_bytes,
        input_bytes.len() as u64,
        &sha256_hex(input_bytes),
    )?;
    let parameters = engine.parameters.dump()?;
    let plan = ParameterShapePlan::new(&engine.model());
    let source = RegistryParameterSource::new(&engine.parameters.registry);
    let policy = engine
        .configuration
        .optimizer_configuration()
        .ok_or(EngineError::Authority)?;
    let state = kamerton_host_optimizer::create_state(policy, &plan, &source)?;
    let bindings = kamerton_host_optimizer::OptimizerStateBindings::new(
        &plan,
        &engine.configuration,
        &source,
    )?;
    let bytes = kamerton_host_optimizer::dump_state_tensorpack(&bindings, &state)?;
    Ok(InitializationRecord::create(
        &engine.model(),
        &input,
        reference("initial_parameters", parameters.bytes()),
        engine.parameters.registry.generation_id(),
        Some(reference("initial_optimizer_state_tensorpack", &bytes)),
    )?)
}

pub(super) fn reference(name: &str, bytes: &[u8]) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        kamerton_tensorpack::CONTRACT_ID.into(),
        kamerton_tensorpack::MEDIA_TYPE.into(),
        format!("{name}.tpk").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}
