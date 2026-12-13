//! Small real-owner fixtures for the native optimizer composition tests.

use std::error::Error;

use crate::configuration::{
    AdmittedConfiguration, ConfigurationRecord, LossIdentity, OptimizerConfiguration,
    OptimizerVariant, ParameterShapePlan, WorkloadConfiguration, serialize_configuration,
};
use crate::data_type::Tensor;
use crate::engine;
use crate::optimizer::{OptimizerFreezeSelection, OptimizerStateArtifactPayloads};
use kamerton_contracts::v1::TensorShape;
use kamerton_cryptography::sha256_hex;
use kamerton_tensorpack::{TensorPackResourceBudget, TensorRecord, decode_tensorpack};

pub(in crate::runner) use super::super::training::when_training_state_is_resumed_tests::SnapshotFixture;
use super::super::{NativeOptimizerGradients, evaluate_optimizer_gradients};
use super::native_optimizer::dump_optimizer;

pub(in crate::runner) fn configuration(
    variant: OptimizerVariant,
    bf16: bool,
    rate: f64,
) -> Result<AdmittedConfiguration, Box<dyn Error>> {
    let execution =
        kamerton_configuration::test_support::educational_execution_configuration(bf16)?;
    let record = ConfigurationRecord::new(
        crate::test_support::model_configuration(1, 1, 1, 1, 1, true)?,
        Some(OptimizerConfiguration::new(
            variant, rate, 0.9, 0.999, 1.0e-8, 0.1,
        )?),
        execution,
        Some(WorkloadConfiguration::new(
            1,
            Some(LossIdentity::MeanSquaredError),
        )?),
    );
    let bytes = serialize_configuration(&record)?;
    Ok(AdmittedConfiguration::admit(
        &bytes,
        bytes.len() as u64,
        &sha256_hex(&bytes),
    )?)
}

pub(in crate::runner) fn fixture(
    variant: OptimizerVariant,
    bf16: bool,
) -> Result<SnapshotFixture, Box<dyn Error>> {
    let phase = configuration(variant, bf16, 0.01)?;
    let initial_record = ConfigurationRecord::new(
        *phase.model_configuration(),
        phase.optimizer_configuration().copied(),
        phase.execution_configuration().clone(),
        None,
    );
    let bytes = serialize_configuration(&initial_record)?;
    let initial_configuration =
        AdmittedConfiguration::admit(&bytes, bytes.len() as u64, &sha256_hex(&bytes))?;
    let mut fixture =
        super::super::training::when_training_state_is_resumed_tests::fixture_with_configuration(
            0x123,
            initial_configuration,
        )?;
    fixture.configuration = phase;
    Ok(fixture)
}

pub(in crate::runner) fn binary32(value: f32) -> Result<Tensor<f32>, Box<dyn Error>> {
    Ok(Tensor::new(vec![value], TensorShape::new(&[1, 1])?)?)
}

pub(in crate::runner) fn gradients(
    fixture: &mut SnapshotFixture,
    input: f32,
    target: f32,
) -> Result<NativeOptimizerGradients, Box<dyn Error>> {
    let input = binary32(input)?;
    let target = binary32(target)?;
    Ok(evaluate_optimizer_gradients(
        &mut fixture.engine,
        &fixture.configuration,
        &input.view()?,
        &engine::GraphTarget::MeanSquaredError(target.view()?),
    )?)
}

pub(in crate::runner) fn freeze(
    fixture: &SnapshotFixture,
    all: bool,
) -> Result<OptimizerFreezeSelection, Box<dyn Error>> {
    let ordinals = if all {
        (0..fixture
            .optimizer
            .optimizer_state()
            .cohort_ages()
            .first_beta_product()
            .len() as u64)
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    Ok(OptimizerFreezeSelection::new(
        &ParameterShapePlan::new(fixture.configuration.model_configuration()),
        &ordinals,
    )?)
}

pub(in crate::runner) fn snapshot(
    fixture: &SnapshotFixture,
) -> Result<(engine::EngineStateDump, OptimizerStateArtifactPayloads), Box<dyn Error>> {
    Ok((
        engine::dump_state(&fixture.engine, fixture.configuration.model_configuration())?,
        dump_optimizer(
            fixture.engine.parameter_registry(),
            &fixture.optimizer,
            &fixture.configuration,
            &fixture.initialization_record,
        )?,
    ))
}

pub(in crate::runner) fn state_records(
    state: &OptimizerStateArtifactPayloads,
) -> Result<Vec<TensorRecord>, Box<dyn Error>> {
    let bytes = state.state_tensorpack_bytes();
    Ok(decode_tensorpack(
        bytes,
        &sha256_hex(bytes),
        TensorPackResourceBudget::new(
            bytes.len() as u64,
            u32::try_from(bytes.len())?,
            bytes.len() as u64,
        ),
    )?)
}

pub(in crate::runner) fn apply(
    fixture: &mut SnapshotFixture,
    all_frozen: bool,
) -> Result<(), Box<dyn Error>> {
    let gradients = gradients(fixture, 2.0, 0.5)?;
    let freeze = freeze(fixture, all_frozen)?;
    Ok(super::super::apply_native_optimizer(
        &mut fixture.engine,
        &mut fixture.optimizer,
        &fixture.configuration,
        &gradients,
        &freeze,
        &fixture.initialization_record,
    )?)
}
