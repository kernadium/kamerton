//! Shared output-head execution and explicit public prediction materialization.
use super::super::CubeClGraphForwardError;
use super::super::activation_cache::ActivationCacheBuilder;
use super::super::forward_state::{OutputForwardState, ResidentTensor};
use super::ForwardPass;
use super::operations::{add_wide_bias, dense_shape, project, project_wide};
use crate::host_boundary::HostTensorShape;
use crate::{CubeClGraphStage, CubeClGraphTensorRole};
use cubecl::prelude::Client;

pub(super) fn execute_output(
    pass: ForwardPass<'_>,
    normalized: &ResidentTensor,
    cache: &mut ActivationCacheBuilder,
) -> Result<OutputForwardState, CubeClGraphForwardError> {
    let ForwardPass {
        client,
        status,
        parameters,
        model,
        workload,
    } = pass;
    let shape = dense_shape(
        workload.batch_size(),
        model.model_width(),
        model.output_width(),
    )?;
    if !model.output_bias() {
        let projection = project(
            client,
            status,
            parameters,
            normalized,
            "output_projection.weight",
            &shape,
            CubeClGraphStage::OutputProjection,
        )?;
        return Ok(OutputForwardState::Biasless {
            compute_weight: projection.compute_weight,
            prediction: projection.projection,
        });
    }
    let projection = project_wide(
        client,
        status,
        parameters,
        normalized,
        "output_projection.weight",
        &shape,
        CubeClGraphStage::OutputProjection,
    )?;
    let bias = parameters.operand(
        client,
        status,
        "output_projection.bias",
        shape.bias(),
        normalized.storage_data_type(),
        CubeClGraphStage::Prediction,
    )?;
    let prediction = add_wide_bias(
        client,
        status,
        &shape,
        &projection.result,
        &bias.wide,
        normalized.storage_data_type(),
    )?;
    cache.record("output_projection")?;
    Ok(OutputForwardState::Biased {
        compute_weight: projection.compute_weight,
        projection: ResidentTensor::binary32(shape.result().clone(), projection.result),
        prediction,
    })
}

pub(in crate::engine) fn publish_prediction(
    client: &Client,
    completion: &crate::engine::completion::CubeClCompletionSlot,
    prediction: &ResidentTensor,
) -> Result<Box<[f32]>, CubeClGraphForwardError> {
    let shape = HostTensorShape::new(prediction.shape(), CubeClGraphTensorRole::Prediction)?;
    let values = prediction
        .storage_data_type()
        .read_as_binary32_with_completion(
            client,
            completion,
            prediction.tensor(),
            shape.dimensions(),
            CubeClGraphStage::Prediction,
        )?;
    Ok(values.into_boxed_slice())
}
