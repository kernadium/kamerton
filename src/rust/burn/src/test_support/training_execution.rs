//! The retained complete training fixture shared by CPU and GPU owner controls.

use crate::engine::{BurnGraphForwardResult, BurnGraphTarget};
use crate::runner::{BurnTrainingState, BurnTrainingStepCandidate};
use kamerton_configuration::LossIdentity;
use kamerton_contracts::v1::TensorShape;
use std::{error::Error, io};

pub(crate) fn prepare_candidate(
    state: &mut BurnTrainingState,
    batch_identity: &str,
) -> Result<BurnTrainingStepCandidate, Box<dyn Error>> {
    let model = *state.configuration().model_configuration();
    let workload = *state
        .configuration()
        .workload_configuration()
        .ok_or("missing test workload")?;
    let forward = forward_fixture(state, batch_identity)?;
    let batch_size = usize::try_from(workload.batch_size())?;
    match workload.loss_identity().ok_or("missing test loss")? {
        LossIdentity::MeanSquaredError => {
            let output_width = usize::try_from(model.output_width())?;
            let count = batch_size
                .checked_mul(output_width)
                .ok_or_else(|| io::Error::other("target extent overflow"))?;
            let target: Vec<f32> = (0..count)
                .map(|index| ((index % 5) as f32 - 2.0) * 0.25)
                .collect();
            let shape = TensorShape::new(&[
                u64::try_from(workload.batch_size())?,
                u64::try_from(model.output_width())?,
            ])?;
            Ok(state.prepare_training_step(
                &forward,
                &BurnGraphTarget::MeanSquaredError {
                    shape: &shape,
                    values: &target,
                },
                batch_identity,
            )?)
        }
        LossIdentity::SoftmaxCrossEntropy => {
            let output_width = usize::try_from(model.output_width())?;
            let class_index = (0..batch_size)
                .map(|index| u32::try_from(index % output_width))
                .collect::<Result<Vec<_>, _>>()?;
            let shape = TensorShape::new(&[u64::try_from(workload.batch_size())?])?;
            Ok(state.prepare_training_step(
                &forward,
                &BurnGraphTarget::SoftmaxCrossEntropy {
                    shape: &shape,
                    class_index: &class_index,
                },
                batch_identity,
            )?)
        }
    }
}

pub(crate) fn forward_fixture(
    state: &mut BurnTrainingState,
    batch_identity: &str,
) -> Result<BurnGraphForwardResult, Box<dyn Error>> {
    let model = *state.configuration().model_configuration();
    let workload = *state
        .configuration()
        .workload_configuration()
        .ok_or("missing test workload")?;
    let batch_size = usize::try_from(workload.batch_size())?;
    let input_width = usize::try_from(model.input_width())?;
    let count = batch_size
        .checked_mul(input_width)
        .ok_or_else(|| io::Error::other("input extent overflow"))?;
    let input = (0..count)
        .map(|index| ((index % 7) as f32 - 3.0) * 0.125)
        .collect::<Vec<_>>();
    let shape = TensorShape::new(&[
        u64::try_from(workload.batch_size())?,
        u64::try_from(model.input_width())?,
    ])?;
    Ok(state.forward(&shape, &input, batch_identity)?)
}
