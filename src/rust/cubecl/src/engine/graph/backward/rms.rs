//! Storage-aware RMSNorm reverse over one retained graph boundary.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{PassStatus, empty_tensor};
use crate::host_boundary::RankTwoHostShape;
use crate::rms_norm::kernel::{self as rms_kernel, RmsBackwardInputs};
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::super::CubeClGraphBackwardError;
use super::super::forward_state::ResidentTensor;
use super::super::graph_storage::GraphStorageDataType;
use super::operations::checked_resident;

#[cfg(test)]
#[path = "rms/when_fixed_rms_gradients_are_executed_tests.rs"]
mod when_fixed_rms_gradients_are_executed_tests;

pub(super) struct RmsGradients {
    pub(super) residual_stream: ResidentTensor,
    pub(super) normalization_scale: ResidentTensor,
}

pub(super) fn backward(
    client: &Client,
    status: &PassStatus,
    residual_stream: &ResidentTensor,
    normalization_scale: &ResidentTensor,
    result_gradient: &ResidentTensor,
    inverse_root_mean_square: &ResidentTensor,
) -> Result<RmsGradients, CubeClGraphBackwardError> {
    let storage_data_type = residual_stream.storage_data_type();
    let (shape, expected_scale) = backward_shape(
        residual_stream.shape(),
        normalization_scale.shape(),
        result_gradient.shape(),
        inverse_root_mean_square.shape(),
    )?;
    validate_storage(
        normalization_scale,
        result_gradient,
        inverse_root_mean_square,
        storage_data_type,
    )?;
    let stage = CubeClGraphStage::RmsResidualStreamGradient;
    let dimensions = shape.matrix_dimensions();
    let wide_residual = storage_data_type.widen_to_binary32(
        client,
        residual_stream.tensor(),
        &dimensions,
        stage,
    )?;
    let wide_scale = storage_data_type.widen_to_binary32(
        client,
        normalization_scale.tensor(),
        &[shape.feature_width()],
        stage,
    )?;
    let wide_result_gradient = storage_data_type.widen_to_binary32(
        client,
        result_gradient.tensor(),
        &dimensions,
        stage,
    )?;
    let inputs = RmsBackwardInputs::new(
        &wide_residual,
        &wide_scale,
        &wide_result_gradient,
        inverse_root_mean_square.tensor(),
    );
    let (projection, inverse_cubed) = row_intermediates(
        client,
        status,
        shape,
        &inputs,
        inverse_root_mean_square.tensor(),
    )?;
    let tensors = ResidualGradientInputs {
        shape,
        source_shape: residual_stream.shape(),
        inputs: &inputs,
        projection: &projection,
        inverse_cubed: &inverse_cubed,
    };
    let residual_stream = launch_residual_gradient(client, status, &tensors, storage_data_type)?;
    let normalization_scale = scale_gradient(client, status, shape, &expected_scale, &inputs)?;
    Ok(RmsGradients {
        residual_stream,
        normalization_scale,
    })
}

fn validate_storage(
    normalization_scale: &ResidentTensor,
    result_gradient: &ResidentTensor,
    inverse_root_mean_square: &ResidentTensor,
    storage_data_type: GraphStorageDataType,
) -> Result<(), CubeClGraphBackwardError> {
    if normalization_scale.storage_data_type() != storage_data_type
        || result_gradient.storage_data_type() != storage_data_type
        || inverse_root_mean_square.storage_data_type() != GraphStorageDataType::Binary32
    {
        Err(CubeClGraphBackwardError::RetainedStateMismatch)
    } else {
        Ok(())
    }
}

fn row_intermediates(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    inputs: &RmsBackwardInputs<'_>,
    inverse: &TensorHandle,
) -> Result<(TensorHandle, TensorHandle), CubeClGraphBackwardError> {
    let row_dimensions = [shape.batch_size()];
    let projection = empty_tensor(
        client,
        CubeClGraphStage::RmsNormalizedGradientProjection,
        &row_dimensions,
    )?;
    let (projection_terms, row_sums) =
        rms_kernel::launch_projection::<f32>(client, shape, inputs, &projection)?;
    status.check_finite(
        client,
        &projection,
        CubeClGraphStage::RmsNormalizedGradientProjection,
    )?;
    // The projection scratch is owned until the check above is read.
    status.retain(projection_terms);
    status.retain(row_sums);
    let inverse_cubed = empty_tensor(
        client,
        CubeClGraphStage::RmsInverseRootMeanSquareCubed,
        &row_dimensions,
    )?;
    rms_kernel::launch_inverse_cubed(client, shape.batch_size(), inverse, &inverse_cubed)?;
    status.check_finite(
        client,
        &inverse_cubed,
        CubeClGraphStage::RmsInverseRootMeanSquareCubed,
    )?;
    Ok((projection, inverse_cubed))
}

struct ResidualGradientInputs<'storage> {
    shape: RankTwoHostShape<'storage>,
    source_shape: &'storage TensorShape,
    inputs: &'storage RmsBackwardInputs<'storage>,
    projection: &'storage TensorHandle,
    inverse_cubed: &'storage TensorHandle,
}

/// Evaluates the residual-stream gradient in binary32 and performs its one declared store.
fn launch_residual_gradient(
    client: &Client,
    status: &PassStatus,
    tensors: &ResidualGradientInputs<'_>,
    storage_data_type: GraphStorageDataType,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    let stage = CubeClGraphStage::RmsResidualStreamGradient;
    let dimensions = tensors.shape.matrix_dimensions();
    let gradient = empty_tensor(client, stage, &dimensions)?;
    rms_kernel::launch_residual_gradient::<f32>(
        client,
        tensors.shape,
        tensors.inputs,
        tensors.projection,
        tensors.inverse_cubed,
        &gradient,
    )?;
    status.check_finite(client, &gradient, stage)?;
    let stored =
        storage_data_type.round_binary32_in_pass(client, status, &gradient, &dimensions, stage)?;
    Ok(ResidentTensor::new(
        tensors.source_shape.clone(),
        stored,
        storage_data_type,
    ))
}

fn scale_gradient(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    expected_shape: &TensorShape,
    inputs: &RmsBackwardInputs<'_>,
) -> Result<ResidentTensor, CubeClGraphBackwardError> {
    let gradient = empty_tensor(
        client,
        CubeClGraphStage::RmsNormalizationScaleGradient,
        &[shape.feature_width()],
    )?;
    let scale_terms = rms_kernel::launch_scale_gradient::<f32>(client, shape, inputs, &gradient)?;
    let result = checked_resident(
        client,
        status,
        expected_shape,
        gradient,
        CubeClGraphStage::RmsNormalizationScaleGradient,
    )?;
    // The term storage is owned until the check above is read.
    status.retain(scale_terms);
    Ok(result)
}

fn backward_shape<'shape>(
    residual_shape: &'shape TensorShape,
    scale_shape: &TensorShape,
    gradient_shape: &TensorShape,
    inverse_shape: &TensorShape,
) -> Result<(RankTwoHostShape<'shape>, TensorShape), CubeClGraphBackwardError> {
    let shape = RankTwoHostShape::new(residual_shape, CubeClGraphTensorRole::ResidualStream)?;
    let expected_scale = TensorShape::new(&[u64::try_from(shape.feature_width())
        .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)?])
    .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)?;
    let expected_inverse = TensorShape::new(&[u64::try_from(shape.batch_size())
        .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)?])
    .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)?;
    if gradient_shape != residual_shape
        || scale_shape != &expected_scale
        || inverse_shape != &expected_inverse
    {
        return Err(CubeClGraphBackwardError::RetainedStateMismatch);
    }
    Ok((shape, expected_scale))
}
