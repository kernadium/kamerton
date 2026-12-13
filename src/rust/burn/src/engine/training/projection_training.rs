//! One resident bfloat16 RMSNorm plus dual-projection training segment on Burn ROCm.

use burn::tensor::{DType, ExecutionError, FloatDType, Tensor, TensorData, Transaction, bf16};

use crate::graph_support::fusion_is_enabled;
use crate::host_boundary::{require_count, validate_host_values};
use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};

use super::InitializedBurnEngine;
use super::rms_norm_training::{
    read_bfloat16_values, read_binary32_values, require_dtype, upload_bfloat16_matrix,
};

#[path = "projection_training/error.rs"]
mod error;
#[path = "projection_training/graph.rs"]
pub(super) mod graph;
#[path = "projection_training/result.rs"]
mod result;

pub use error::BurnProjectionTrainingError;
use graph::{
    FirstBlockProjectionGraph, ProjectionDimensions, build_first_block_projection_graph,
    projection_dimensions, required_gradient,
};
pub use result::BurnProjectionTrainingResult;
const BOUNDARY_TENSOR_COUNT: usize = 6;

struct ProjectionOutputs {
    up_projection: Tensor<2>,
    gate_projection: Tensor<2>,
    residual_stream_gradient: Tensor<2>,
    normalization_scale_gradient: Tensor<1>,
    up_weight_gradient: Tensor<2>,
    gate_weight_gradient: Tensor<2>,
    matmul_failures: super::projection::ProjectionContext,
}

struct TerminalData {
    up_projection: TensorData,
    gate_projection: TensorData,
    residual_stream_gradient: TensorData,
    normalization_scale_gradient: TensorData,
    up_weight_gradient: TensorData,
    gate_weight_gradient: TensorData,
}

/// Executes first-block RMSNorm and both independent projections forward and reverse on ROCm.
///
/// Residuals, normalized activations, both compute weights, projection results, projection-result
/// gradients, and both projection input gradients use bfloat16 storage. RMS statistics, immutable
/// weight masters, and all parameter gradients remain fp32. The rust_burn-owned Burn backend extension
/// calls Burn's pinned vendor matmul for true bfloat16 operands and requests fp32 output only for
/// each master-weight gradient contraction. One Burn tape joins both branches before RMSNorm
/// reverse, and no tensor is read until the six declared terminal outputs are synchronized in one
/// transaction. Every custom GPU contraction calls Burn's pinned output-typed library launcher;
/// the CPU arm uses Burn Flex's own FP32 GEMM and the selected store. No vendor algorithm is copied.
///
/// This source candidate stops before SiLU/SwiGLU and remains unregistered and unattested. It makes
/// no whole-block, optimizer, conformance, kernel-selection, runner, or artifact-publication claim.
///
/// # Errors
///
/// Returns a typed route, dtype, parameter, shape, input, gradient, or boundary refusal without
/// publishing a partial result.
pub fn execute_first_block_projections_bf16_training_unregistered(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    up_projection_gradient: &[f32],
    gate_projection_gradient: &[f32],
) -> Result<BurnProjectionTrainingResult, BurnProjectionTrainingError> {
    let dimensions = projection_dimensions(engine)?;
    validate_inputs(
        residual_stream,
        up_projection_gradient,
        gate_projection_gradient,
        dimensions.residual_count,
        dimensions.projection_count,
    )?;
    let graph = build_first_block_projection_graph(engine, residual_stream, &dimensions)?;
    let outputs = reverse(
        graph,
        up_projection_gradient,
        gate_projection_gradient,
        &dimensions,
    )?;
    let terminal = execute_transaction(outputs)?;
    read_result(engine, dimensions, terminal)
}

fn reverse(
    graph: FirstBlockProjectionGraph,
    up_projection_gradient: &[f32],
    gate_projection_gradient: &[f32],
    dimensions: &ProjectionDimensions,
) -> Result<ProjectionOutputs, BurnProjectionTrainingError> {
    let device = graph.rms_norm.normalization_scale.device();
    let up_projection_gradient = upload_bfloat16_matrix(
        up_projection_gradient,
        [dimensions.batch_size, dimensions.intermediate_width],
        &device,
    );
    let gate_projection_gradient = upload_bfloat16_matrix(
        gate_projection_gradient,
        [dimensions.batch_size, dimensions.intermediate_width],
        &device,
    );
    let objective = (graph.up_projection.clone().cast(FloatDType::F32)
        * up_projection_gradient.cast(FloatDType::F32))
    .sum()
        + (graph.gate_projection.clone().cast(FloatDType::F32)
            * gate_projection_gradient.cast(FloatDType::F32))
        .sum();
    let gradients = objective.backward();
    let outputs = ProjectionOutputs {
        residual_stream_gradient: required_gradient(
            &graph.rms_norm.residual_stream,
            &gradients,
            BurnGraphTensorRole::ResidualStream,
        )?,
        normalization_scale_gradient: required_gradient(
            &graph.rms_norm.normalization_scale,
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
        up_projection: graph.up_projection,
        gate_projection: graph.gate_projection,
        matmul_failures: graph.matmul_failures,
    };
    require_output_data_types(&outputs)?;
    Ok(outputs)
}

fn execute_transaction(
    outputs: ProjectionOutputs,
) -> Result<TerminalData, BurnProjectionTrainingError> {
    let matmul_failures = outputs.matmul_failures;
    let boundary = Transaction::default()
        .register(outputs.up_projection.without_autodiff())
        .register(outputs.gate_projection.without_autodiff())
        .register(outputs.residual_stream_gradient.without_autodiff())
        .register(outputs.normalization_scale_gradient.without_autodiff())
        .register(outputs.up_weight_gradient.without_autodiff())
        .register(outputs.gate_weight_gradient.without_autodiff())
        .try_execute();
    let boundary = resolve_projection_boundary(boundary, &matmul_failures)?;
    let boundary_count = boundary.len();
    let [
        up_projection,
        gate_projection,
        residual_stream_gradient,
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
    ] = <[TensorData; BOUNDARY_TENSOR_COUNT]>::try_from(boundary).map_err(|_boundary| {
        BurnProjectionTrainingError::BoundaryTensorCountMismatch {
            expected: BOUNDARY_TENSOR_COUNT,
            actual: boundary_count,
        }
    })?;
    Ok(TerminalData {
        up_projection,
        gate_projection,
        residual_stream_gradient,
        normalization_scale_gradient,
        up_weight_gradient,
        gate_weight_gradient,
    })
}

pub(super) fn resolve_projection_boundary(
    boundary: Result<Vec<TensorData>, ExecutionError>,
    matmul_failures: &super::projection::ProjectionContext,
) -> Result<Vec<TensorData>, BurnProjectionTrainingError> {
    if let Some(detail) = matmul_failures.detail() {
        return Err(BurnProjectionTrainingError::MatmulSetup { detail });
    }
    boundary.map_err(|error| BurnProjectionTrainingError::BoundaryTransaction {
        detail: format!("{error:?}"),
    })
}

fn read_result(
    engine: &InitializedBurnEngine,
    dimensions: ProjectionDimensions,
    terminal: TerminalData,
) -> Result<BurnProjectionTrainingResult, BurnProjectionTrainingError> {
    let up_projection = read_bfloat16_values(
        &terminal.up_projection,
        BurnGraphStage::UpProjection,
        dimensions.projection_count,
        None,
    )?;
    let gate_projection = read_bfloat16_values(
        &terminal.gate_projection,
        BurnGraphStage::GateProjection,
        dimensions.projection_count,
        None,
    )?;
    let gradients = read_first_block_gradients(
        &dimensions,
        BurnGraphStage::RmsResidualStreamGradient,
        FirstBlockGradientData {
            residual_stream: &terminal.residual_stream_gradient,
            normalization_scale: &terminal.normalization_scale_gradient,
            up_weight: &terminal.up_weight_gradient,
            gate_weight: &terminal.gate_weight_gradient,
        },
    )?;
    Ok(BurnProjectionTrainingResult {
        projection_shape: dimensions.projection_shape,
        parameter_generation_id: engine.parameter_registry.generation_id().clone(),
        up_projection,
        gate_projection,
        residual_stream_gradient: gradients.residual_stream,
        normalization_scale_gradient: gradients.normalization_scale,
        up_projection_weight_gradient: gradients.up_weight,
        gate_projection_weight_gradient: gradients.gate_weight,
        fusion_enabled: fusion_is_enabled(engine.uses_rocm_runtime()),
    })
}

pub(super) struct FirstBlockGradientData<'a> {
    pub(super) residual_stream: &'a TensorData,
    pub(super) normalization_scale: &'a TensorData,
    pub(super) up_weight: &'a TensorData,
    pub(super) gate_weight: &'a TensorData,
}

pub(super) struct FirstBlockGradients {
    pub(super) residual_stream: Vec<bf16>,
    pub(super) normalization_scale: Vec<f32>,
    pub(super) up_weight: Vec<f32>,
    pub(super) gate_weight: Vec<f32>,
}

pub(super) fn read_first_block_gradients(
    dimensions: &ProjectionDimensions,
    residual_stage: BurnGraphStage,
    data: FirstBlockGradientData<'_>,
) -> Result<FirstBlockGradients, BurnGraphError> {
    Ok(FirstBlockGradients {
        residual_stream: read_bfloat16_values(
            data.residual_stream,
            residual_stage,
            dimensions.residual_count,
            Some(BurnGraphTensorRole::ResidualStream),
        )?,
        normalization_scale: read_binary32_values(
            data.normalization_scale,
            BurnGraphStage::RmsNormalizationScaleGradient,
            dimensions.model_width,
            Some(BurnGraphTensorRole::NormalizationScale),
        )?,
        up_weight: read_binary32_values(
            data.up_weight,
            BurnGraphStage::UpProjectionWeightGradient,
            dimensions.weight_count,
            Some(BurnGraphTensorRole::UpProjectionWeight),
        )?,
        gate_weight: read_binary32_values(
            data.gate_weight,
            BurnGraphStage::GateProjectionWeightGradient,
            dimensions.weight_count,
            Some(BurnGraphTensorRole::GateProjectionWeight),
        )?,
    })
}

fn validate_inputs(
    residual_stream: &[f32],
    up_projection_gradient: &[f32],
    gate_projection_gradient: &[f32],
    residual_count: usize,
    projection_count: usize,
) -> Result<(), BurnGraphError> {
    require_count(
        BurnGraphTensorRole::ResidualStream,
        residual_count,
        residual_stream.len(),
    )?;
    require_count(
        BurnGraphTensorRole::UpProjection,
        projection_count,
        up_projection_gradient.len(),
    )?;
    require_count(
        BurnGraphTensorRole::GateProjection,
        projection_count,
        gate_projection_gradient.len(),
    )?;
    validate_host_values(BurnGraphTensorRole::ResidualStream, residual_stream)?;
    validate_host_values(BurnGraphTensorRole::UpProjection, up_projection_gradient)?;
    validate_host_values(
        BurnGraphTensorRole::GateProjection,
        gate_projection_gradient,
    )?;
    Ok(())
}

fn require_output_data_types(outputs: &ProjectionOutputs) -> Result<(), BurnGraphError> {
    require_dtype(
        &outputs.up_projection,
        DType::BF16,
        BurnGraphStage::UpProjection,
    )?;
    require_dtype(
        &outputs.gate_projection,
        DType::BF16,
        BurnGraphStage::GateProjection,
    )?;
    require_dtype(
        &outputs.residual_stream_gradient,
        DType::BF16,
        BurnGraphStage::RmsResidualStreamGradient,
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
    Ok(())
}
