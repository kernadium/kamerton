//! Single terminal transaction for rust_burn's first residual block.

use burn::tensor::{TensorData, Transaction};

use crate::graph_support::fusion_is_enabled;
use crate::{BurnGraphStage, BurnGraphTensorRole};

use super::super::InitializedBurnEngine;
use super::super::projection_training::graph::ProjectionDimensions;
use super::super::projection_training::{FirstBlockGradientData, read_first_block_gradients};
use super::super::rms_norm_training::{read_bfloat16_values, read_binary32_values};
use super::graph::GraphOutputs;
use super::{BurnResidualBlockTrainingError, BurnResidualBlockTrainingResult};

const BOUNDARY_TENSOR_COUNT: usize = 6;

struct TerminalData {
    next_residual_stream: TensorData,
    residual_stream_gradient: TensorData,
    normalization_scale_gradient: TensorData,
    up_weight_gradient: TensorData,
    gate_weight_gradient: TensorData,
    down_weight_gradient: TensorData,
}

pub(super) fn read(
    engine: &InitializedBurnEngine,
    dimensions: ProjectionDimensions,
    outputs: GraphOutputs,
) -> Result<BurnResidualBlockTrainingResult, BurnResidualBlockTrainingError> {
    let terminal = execute_transaction(outputs)?;
    let next_residual_stream = read_bfloat16_values(
        &terminal.next_residual_stream,
        BurnGraphStage::NextResidualStream,
        dimensions.residual_count,
        None,
    )?;
    let gradients = read_first_block_gradients(
        &dimensions,
        BurnGraphStage::ResidualStreamGradient,
        FirstBlockGradientData {
            residual_stream: &terminal.residual_stream_gradient,
            normalization_scale: &terminal.normalization_scale_gradient,
            up_weight: &terminal.up_weight_gradient,
            gate_weight: &terminal.gate_weight_gradient,
        },
    )?;
    Ok(BurnResidualBlockTrainingResult {
        residual_shape: dimensions.residual_shape,
        parameter_generation_id: engine.parameter_registry.generation_id().clone(),
        next_residual_stream,
        residual_stream_gradient: gradients.residual_stream,
        normalization_scale_gradient: gradients.normalization_scale,
        up_projection_weight_gradient: gradients.up_weight,
        gate_projection_weight_gradient: gradients.gate_weight,
        down_projection_weight_gradient: read_binary32_values(
            &terminal.down_weight_gradient,
            BurnGraphStage::DownProjectionWeightGradient,
            dimensions.weight_count,
            Some(BurnGraphTensorRole::DownProjectionWeight),
        )?,
        fusion_enabled: fusion_is_enabled(engine.uses_rocm_runtime()),
    })
}

fn execute_transaction(
    outputs: GraphOutputs,
) -> Result<TerminalData, BurnResidualBlockTrainingError> {
    let matmul_failures = outputs.matmul_failures;
    let boundary = Transaction::default()
        .register(outputs.next_residual_stream.without_autodiff())
        .register(outputs.residual_stream_gradient.without_autodiff())
        .register(outputs.normalization_scale_gradient.without_autodiff())
        .register(outputs.up_weight_gradient.without_autodiff())
        .register(outputs.gate_weight_gradient.without_autodiff())
        .register(outputs.down_weight_gradient.without_autodiff())
        .try_execute();
    if let Some(detail) = matmul_failures.detail() {
        return Err(BurnResidualBlockTrainingError::ProjectionPrerequisite {
            source: super::super::projection_training::BurnProjectionTrainingError::MatmulSetup {
                detail,
            },
        });
    }
    let boundary =
        boundary.map_err(
            |error| BurnResidualBlockTrainingError::BoundaryTransaction {
                detail: format!("{error:?}"),
            },
        )?;
    let boundary_count = boundary.len();
    let [
        next_residual_stream,
        residual_stream_gradient,
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
        down_weight_gradient,
    ] = <[TensorData; BOUNDARY_TENSOR_COUNT]>::try_from(boundary).map_err(|_boundary| {
        BurnResidualBlockTrainingError::BoundaryTensorCountMismatch {
            expected: BOUNDARY_TENSOR_COUNT,
            actual: boundary_count,
        }
    })?;
    Ok(TerminalData {
        next_residual_stream,
        residual_stream_gradient,
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
        down_weight_gradient,
    })
}
