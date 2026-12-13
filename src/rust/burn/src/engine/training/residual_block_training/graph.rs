//! Resident forward/reverse construction for rust_burn's first residual block.

use burn::tensor::{DType, FloatDType, Tensor};

use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};

use super::super::InitializedBurnEngine;
use super::super::projection::project_stored;
use super::super::projection_training::graph::{
    FirstBlockProjectionGraph, ProjectionDimensions, build_first_block_projection_graph,
    required_gradient, required_rank_two,
};
use super::super::rms_norm_training::{require_dtype, upload_bfloat16_matrix};
use super::super::swiglu::activate_stored;
use super::BurnResidualBlockTrainingError;

const FIRST_BLOCK_DOWN_WEIGHT: &str = "blocks.00000000.down_projection.weight";

pub(super) struct GraphOutputs {
    pub(super) next_residual_stream: Tensor<2>,
    pub(super) residual_stream_gradient: Tensor<2>,
    pub(super) normalization_scale_gradient: Tensor<1>,
    pub(super) up_weight_gradient: Tensor<2>,
    pub(super) gate_weight_gradient: Tensor<2>,
    pub(super) down_weight_gradient: Tensor<2>,
    pub(super) matmul_failures: super::super::projection::ProjectionContext,
}

struct ForwardGraph {
    residual_stream: Tensor<2>,
    normalization_scale: Tensor<1>,
    up_weight: Tensor<2>,
    gate_weight: Tensor<2>,
    down_weight: Tensor<2>,
    next_residual_stream: Tensor<2>,
    matmul_failures: super::super::projection::ProjectionContext,
}

pub(super) fn execute(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    result_gradient: &[f32],
    dimensions: &ProjectionDimensions,
) -> Result<GraphOutputs, BurnResidualBlockTrainingError> {
    let graph = build_forward(engine, residual_stream, dimensions)?;
    reverse(graph, result_gradient, dimensions)
}

fn build_forward(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    dimensions: &ProjectionDimensions,
) -> Result<ForwardGraph, BurnResidualBlockTrainingError> {
    let down_weight = required_rank_two(
        engine,
        FIRST_BLOCK_DOWN_WEIGHT,
        [dimensions.model_width, dimensions.intermediate_width],
    )?
    .require_grad();
    let FirstBlockProjectionGraph {
        rms_norm,
        up_weight,
        gate_weight,
        up_projection,
        gate_projection,
        matmul_failures,
    } = build_first_block_projection_graph(engine, residual_stream, dimensions)?;
    let gated_activation = activate_stored(up_projection, gate_projection);
    let down_projection = project_stored(
        gated_activation,
        down_weight.clone().cast(FloatDType::BF16).transpose(),
        matmul_failures.clone(),
    );
    let next_residual_stream = (rms_norm.residual_stream.clone().cast(FloatDType::F32)
        + down_projection.cast(FloatDType::F32))
    .cast(FloatDType::BF16);
    Ok(ForwardGraph {
        residual_stream: rms_norm.residual_stream,
        normalization_scale: rms_norm.normalization_scale,
        up_weight,
        gate_weight,
        down_weight,
        next_residual_stream,
        matmul_failures,
    })
}

fn reverse(
    graph: ForwardGraph,
    result_gradient: &[f32],
    dimensions: &ProjectionDimensions,
) -> Result<GraphOutputs, BurnResidualBlockTrainingError> {
    let device = graph.normalization_scale.device();
    let result_gradient = upload_bfloat16_matrix(
        result_gradient,
        [dimensions.batch_size, dimensions.model_width],
        &device,
    );
    let objective = (graph.next_residual_stream.clone().cast(FloatDType::F32)
        * result_gradient.cast(FloatDType::F32))
    .sum();
    let gradients = objective.backward();
    let outputs = GraphOutputs {
        residual_stream_gradient: required_gradient(
            &graph.residual_stream,
            &gradients,
            BurnGraphTensorRole::ResidualStream,
        )?,
        normalization_scale_gradient: required_gradient(
            &graph.normalization_scale,
            &gradients,
            BurnGraphTensorRole::NormalizationScale,
        )?,
        up_weight_gradient: required_gradient(
            &graph.up_weight,
            &gradients,
            BurnGraphTensorRole::UpProjectionWeight,
        )?,
        gate_weight_gradient: required_gradient(
            &graph.gate_weight,
            &gradients,
            BurnGraphTensorRole::GateProjectionWeight,
        )?,
        down_weight_gradient: required_gradient(
            &graph.down_weight,
            &gradients,
            BurnGraphTensorRole::DownProjectionWeight,
        )?,
        next_residual_stream: graph.next_residual_stream,
        matmul_failures: graph.matmul_failures,
    };
    require_output_data_types(&outputs)?;
    Ok(outputs)
}

fn require_output_data_types(outputs: &GraphOutputs) -> Result<(), BurnGraphError> {
    require_dtype(
        &outputs.next_residual_stream,
        DType::BF16,
        BurnGraphStage::NextResidualStream,
    )?;
    require_dtype(
        &outputs.residual_stream_gradient,
        DType::BF16,
        BurnGraphStage::ResidualStreamGradient,
    )?;
    require_dtype(
        &outputs.normalization_scale_gradient,
        DType::F32,
        BurnGraphStage::RmsNormalizationScaleGradient,
    )?;
    require_dtype(
        &outputs.up_weight_gradient,
        DType::F32,
        BurnGraphStage::UpProjectionWeightGradient,
    )?;
    require_dtype(
        &outputs.gate_weight_gradient,
        DType::F32,
        BurnGraphStage::GateProjectionWeightGradient,
    )?;
    require_dtype(
        &outputs.down_weight_gradient,
        DType::F32,
        BurnGraphStage::DownProjectionWeightGradient,
    )
}
