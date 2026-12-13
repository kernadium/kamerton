//! RMSNorm forward over widened stored residuals with binary32 statistics and one declared store.

use cubecl::prelude::Client;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::TensorShape;

use crate::graph_support::{PassStatus, empty_tensor};
use crate::host_boundary::{HostTensorShape, RankTwoHostShape};
use crate::rms_norm::kernel as rms_kernel;
use crate::{CubeClGraphStage, CubeClGraphTensorRole};

use super::super::CubeClGraphForwardError;
use super::super::forward_state::{ResidentTensor, RmsForwardState};
use super::operations::vector_shape;
use super::parameters::Operand;

#[cfg(test)]
#[path = "normalization/when_native_statistics_are_retained_tests.rs"]
mod when_native_statistics_are_retained_tests;

#[cfg(test)]
#[path = "normalization/when_fixed_rms_statistics_are_executed_tests.rs"]
mod when_fixed_rms_statistics_are_executed_tests;

#[cfg(test)]
pub(super) fn rms_norm(
    client: &Client,
    residual_stream: &ResidentTensor,
    normalization_scale: &TensorHandle,
    rms_epsilon: f64,
) -> Result<RmsForwardState, CubeClGraphForwardError> {
    let storage_data_type = residual_stream.storage_data_type();
    let shape = RankTwoHostShape::new(
        residual_stream.shape(),
        CubeClGraphTensorRole::ResidualStream,
    )?;
    let dimensions = &[shape.feature_width()];
    let status = PassStatus::default();
    let stored = storage_data_type.round_binary32_in_pass(
        client,
        &status,
        normalization_scale,
        dimensions,
        CubeClGraphStage::RmsNormalized,
    )?;
    let wide = storage_data_type.widen_to_binary32(
        client,
        &stored,
        dimensions,
        CubeClGraphStage::RmsNormalized,
    )?;
    let normalization = rms_norm_operand(
        client,
        &status,
        residual_stream,
        &Operand {
            stored: ResidentTensor::new(
                vector_shape(shape.feature_width())?,
                stored,
                storage_data_type,
            ),
            wide,
        },
        rms_epsilon,
    );
    // A failed check is reported before any later refusal, as it happened first.
    status.finish(client)?;
    normalization
}

pub(super) fn rms_norm_operand(
    client: &Client,
    status: &PassStatus,
    residual_stream: &ResidentTensor,
    scale: &Operand,
    rms_epsilon: f64,
) -> Result<RmsForwardState, CubeClGraphForwardError> {
    let storage_data_type = residual_stream.storage_data_type();
    let shape = RankTwoHostShape::new(
        residual_stream.shape(),
        CubeClGraphTensorRole::ResidualStream,
    )?;
    let compute_epsilon = validate_rms_epsilon(rms_epsilon)?;
    let scale_shape = vector_shape(shape.feature_width())?;
    let stage = CubeClGraphStage::RmsNormalized;
    let dimensions = shape.matrix_dimensions();
    let wide_residual = storage_data_type.widen_to_binary32(
        client,
        residual_stream.tensor(),
        &dimensions,
        stage,
    )?;
    let statistics = rms_statistics(client, status, shape, &wide_residual, compute_epsilon)?;
    let wide_normalized = rms_normalized(
        client,
        status,
        shape,
        &wide_residual,
        &scale.wide,
        &statistics.inverse_root_mean_square,
    )?;
    let normalized = storage_data_type.round_binary32_in_pass(
        client,
        status,
        &wide_normalized,
        &dimensions,
        stage,
    )?;
    Ok(RmsForwardState {
        normalization_scale: ResidentTensor::new(
            scale_shape,
            scale.stored.tensor().clone(),
            storage_data_type,
        ),
        mean_square: ResidentTensor::binary32(statistics.shape.clone(), statistics.mean_square),
        inverse_root_mean_square: ResidentTensor::binary32(
            statistics.shape,
            statistics.inverse_root_mean_square,
        ),
        normalized: ResidentTensor::new(
            residual_stream.shape().clone(),
            normalized,
            storage_data_type,
        ),
    })
}

fn validate_rms_epsilon(rms_epsilon: f64) -> Result<f32, CubeClGraphForwardError> {
    let compute_epsilon = rms_epsilon as f32;
    if rms_epsilon.is_finite()
        && rms_epsilon > 0.0
        && compute_epsilon.is_finite()
        && compute_epsilon > 0.0
    {
        Ok(compute_epsilon)
    } else {
        Err(crate::CubeClGraphError::InvalidRmsEpsilon {
            value_bits: compute_epsilon.to_bits(),
        }
        .into())
    }
}

struct RmsStatistics {
    shape: TensorShape,
    mean_square: TensorHandle,
    inverse_root_mean_square: TensorHandle,
}

/// Evaluates the binary32 row statistics, each stored once in binary32.
fn rms_statistics(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    residual_stream: &TensorHandle,
    compute_epsilon: f32,
) -> Result<RmsStatistics, CubeClGraphForwardError> {
    let statistic_shape = vector_shape(shape.batch_size())?;
    let statistic_host =
        HostTensorShape::new(&statistic_shape, CubeClGraphTensorRole::ResidualStream)?;
    let mean_square = empty_tensor(
        client,
        CubeClGraphStage::RmsMeanSquare,
        statistic_host.dimensions(),
    )?;
    let root_argument = empty_tensor(
        client,
        CubeClGraphStage::RmsRootArgument,
        statistic_host.dimensions(),
    )?;
    let inverse = empty_tensor(
        client,
        CubeClGraphStage::RmsInverseRootMeanSquare,
        statistic_host.dimensions(),
    )?;
    let (square_terms, row_sums) = rms_kernel::launch_statistics::<f32>(
        client,
        shape,
        compute_epsilon,
        residual_stream,
        &mean_square,
        &root_argument,
        &inverse,
    )?;
    status.check_finite(client, &mean_square, CubeClGraphStage::RmsMeanSquare)?;
    status.check_finite(client, &root_argument, CubeClGraphStage::RmsRootArgument)?;
    status.check_finite(client, &inverse, CubeClGraphStage::RmsInverseRootMeanSquare)?;
    // The statistics scratch is owned until the three checks above are read.
    status.retain(square_terms);
    status.retain(row_sums);
    Ok(RmsStatistics {
        shape: statistic_shape,
        mean_square,
        inverse_root_mean_square: inverse,
    })
}

/// Evaluates the normalized binary32 result before its declared store.
fn rms_normalized(
    client: &Client,
    status: &PassStatus,
    shape: RankTwoHostShape<'_>,
    residual_stream: &TensorHandle,
    normalization_scale: &TensorHandle,
    inverse_root_mean_square: &TensorHandle,
) -> Result<TensorHandle, CubeClGraphForwardError> {
    let normalized = empty_tensor(
        client,
        CubeClGraphStage::RmsNormalized,
        &shape.matrix_dimensions(),
    )?;
    rms_kernel::launch_normalize::<f32>(
        client,
        shape.element_count(),
        shape.feature_width(),
        residual_stream,
        normalization_scale,
        inverse_root_mean_square,
        &normalized,
    )?;
    status.check_finite(client, &normalized, CubeClGraphStage::RmsNormalized)?;
    Ok(normalized)
}
