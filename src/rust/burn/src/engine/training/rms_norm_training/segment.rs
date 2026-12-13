//! Developer-only first-block readback witness; ordinary graph construction stays shared.

use burn::tensor::{DType, FloatDType, TensorData, Transaction};
use kamerton_contracts::v1::TensorShape;

use super::{
    BOUNDARY_TENSOR_COUNT, BurnRmsNormTrainingError, BurnRmsNormTrainingResult,
    FirstBlockRmsNormGraph, InitializedBurnEngine, read_bfloat16_values, read_binary32_values,
    require_dtype, upload_bfloat16_matrix,
};
use crate::graph_support::fusion_is_enabled;
use crate::{BurnGraphError, BurnGraphStage, BurnGraphTensorRole};

pub(super) fn reverse_graph(
    graph: &FirstBlockRmsNormGraph,
    result_gradient: &[f32],
    [batch_size, model_width]: [usize; 2],
    device: &burn::tensor::Device,
) -> Result<(burn::tensor::Tensor<2>, burn::tensor::Tensor<1>), BurnRmsNormTrainingError> {
    let result_gradient =
        upload_bfloat16_matrix(result_gradient, [batch_size, model_width], device);
    let objective = (graph.normalized.clone().cast(FloatDType::F32)
        * result_gradient.cast(FloatDType::F32))
    .sum();
    let gradients = objective.backward();
    let residual_stream_gradient =
        graph
            .residual_stream
            .grad(&gradients)
            .ok_or(BurnGraphError::MissingGradient {
                role: BurnGraphTensorRole::ResidualStream,
            })?;
    let normalization_scale_gradient =
        graph
            .normalization_scale
            .grad(&gradients)
            .ok_or(BurnGraphError::MissingGradient {
                role: BurnGraphTensorRole::NormalizationScale,
            })?;

    Ok((residual_stream_gradient, normalization_scale_gradient))
}

pub(super) fn read_terminal(
    graph: FirstBlockRmsNormGraph,
    (residual_stream_gradient, normalization_scale_gradient): (
        burn::tensor::Tensor<2>,
        burn::tensor::Tensor<1>,
    ),
) -> Result<Vec<TensorData>, BurnRmsNormTrainingError> {
    require_dtype(
        &graph.normalized,
        DType::BF16,
        BurnGraphStage::RmsNormalized,
    )?;
    require_dtype(
        &graph.mean_square,
        DType::F32,
        BurnGraphStage::RmsMeanSquare,
    )?;
    require_dtype(
        &graph.inverse_root_mean_square,
        DType::F32,
        BurnGraphStage::RmsInverseRootMeanSquare,
    )?;
    require_dtype(
        &residual_stream_gradient,
        DType::BF16,
        BurnGraphStage::RmsResidualStreamGradient,
    )?;
    require_dtype(
        &normalization_scale_gradient,
        DType::F32,
        BurnGraphStage::RmsNormalizationScaleGradient,
    )?;

    // Burn returns gradients on the inner backend while retained forward values remain wrapped by
    // autodiff. Normalize every terminal value to that same inner ROCm backend before asking
    // Burn's transaction API for the one declared boundary read; `no_grad` never materializes data.
    let normalized = graph.normalized.without_autodiff();
    let mean_square = graph.mean_square.without_autodiff();
    let inverse_root_mean_square = graph.inverse_root_mean_square.without_autodiff();
    let residual_stream_gradient = residual_stream_gradient.without_autodiff();
    let normalization_scale_gradient = normalization_scale_gradient.without_autodiff();

    let boundary = Transaction::default()
        .register(normalized)
        .register(mean_square)
        .register(inverse_root_mean_square)
        .register(residual_stream_gradient)
        .register(normalization_scale_gradient)
        .try_execute()
        .map_err(|error| BurnRmsNormTrainingError::BoundaryTransaction {
            detail: format!("{error:?}"),
        })?;
    Ok(boundary)
}

pub(super) fn assemble_result(
    engine: &InitializedBurnEngine,
    (batch_size, model_width, element_count): (usize, usize, usize),
    boundary: Vec<TensorData>,
) -> Result<BurnRmsNormTrainingResult, BurnRmsNormTrainingError> {
    let configured_batch_size = engine.require_workload()?.batch_size();
    let boundary_count = boundary.len();
    let [
        normalized,
        mean_square,
        inverse_root_mean_square,
        residual_stream_gradient,
        normalization_scale_gradient,
    ] = <[TensorData; BOUNDARY_TENSOR_COUNT]>::try_from(boundary).map_err(|_boundary| {
        BurnRmsNormTrainingError::BoundaryTensorCountMismatch {
            expected: BOUNDARY_TENSOR_COUNT,
            actual: boundary_count,
        }
    })?;

    let shape = TensorShape::new(&[
        u64::try_from(batch_size).map_err(|_error| {
            BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
                batch_size: configured_batch_size,
                model_width: engine.model_configuration.model_width(),
            }
        })?,
        u64::try_from(model_width).map_err(|_error| {
            BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
                batch_size: configured_batch_size,
                model_width: engine.model_configuration.model_width(),
            }
        })?,
    ])
    .map_err(|source| BurnRmsNormTrainingError::ResultShape { source })?;
    Ok(BurnRmsNormTrainingResult {
        shape,
        parameter_generation_id: engine.parameter_registry.generation_id().clone(),
        normalized: read_bfloat16_values(
            &normalized,
            BurnGraphStage::RmsNormalized,
            element_count,
            None,
        )?,
        mean_square: read_binary32_values(
            &mean_square,
            BurnGraphStage::RmsMeanSquare,
            batch_size,
            None,
        )?,
        inverse_root_mean_square: read_binary32_values(
            &inverse_root_mean_square,
            BurnGraphStage::RmsInverseRootMeanSquare,
            batch_size,
            None,
        )?,
        residual_stream_gradient: read_bfloat16_values(
            &residual_stream_gradient,
            BurnGraphStage::RmsResidualStreamGradient,
            element_count,
            Some(BurnGraphTensorRole::ResidualStream),
        )?,
        normalization_scale_gradient: read_binary32_values(
            &normalization_scale_gradient,
            BurnGraphStage::RmsNormalizationScaleGradient,
            model_width,
            Some(BurnGraphTensorRole::NormalizationScale),
        )?,
        fusion_enabled: fusion_is_enabled(engine.uses_rocm_runtime()),
    })
}
