//! Shared resident graph construction for rust_burn's first-block projection segments.

use burn::tensor::{DType, FloatDType, Gradients, Tensor};
use kamerton_contracts::v1::TensorShape;

use crate::host_boundary::{require_count, validate_host_values};
use crate::{BurnGraphError, BurnGraphTensorRole};

use super::super::projection::{ProjectionContext, project_stored};
use super::super::rms_norm_training::{
    BurnRmsNormTrainingError, FirstBlockRmsNormGraph, build_first_block_rms_norm_graph,
    dimensions as rms_norm_dimensions, require_bfloat16_execution, require_selected_runtime_route,
};
use super::super::{BurnParameterLookupError, InitializedBurnEngine};
use super::BurnProjectionTrainingError;

const FIRST_BLOCK_NORMALIZATION_SCALE: &str = "blocks.00000000.normalization_scale";
const FIRST_BLOCK_UP_WEIGHT: &str = "blocks.00000000.up_projection.weight";
const FIRST_BLOCK_GATE_WEIGHT: &str = "blocks.00000000.gate_projection.weight";

pub(in crate::engine) struct ProjectionDimensions {
    pub(in crate::engine) batch_size: usize,
    pub(in crate::engine) model_width: usize,
    pub(in crate::engine) residual_count: usize,
    pub(in crate::engine) intermediate_width: usize,
    pub(in crate::engine) projection_count: usize,
    pub(in crate::engine) weight_count: usize,
    pub(in crate::engine) residual_shape: TensorShape,
    pub(in crate::engine) projection_shape: TensorShape,
}

pub(in crate::engine) struct FirstBlockProjectionGraph {
    pub(in crate::engine) rms_norm: FirstBlockRmsNormGraph,
    pub(in crate::engine) up_weight: Tensor<2>,
    pub(in crate::engine) gate_weight: Tensor<2>,
    pub(in crate::engine) up_projection: Tensor<2>,
    pub(in crate::engine) gate_projection: Tensor<2>,
    pub(in crate::engine) matmul_failures: ProjectionContext,
}

pub(in crate::engine) fn projection_dimensions(
    engine: &InitializedBurnEngine,
) -> Result<ProjectionDimensions, BurnProjectionTrainingError> {
    require_selected_runtime_route(engine)?;
    require_bfloat16_execution(engine)?;
    let (batch_size, model_width, residual_count) = rms_norm_dimensions(engine)?;
    let configured_batch_size = engine.require_workload()?.batch_size();
    let intermediate_width = usize::try_from(engine.model_configuration.intermediate_width())
        .map_err(
            |_error| BurnProjectionTrainingError::IntermediateDimensionUnrepresentable {
                intermediate_width: engine.model_configuration.intermediate_width(),
            },
        )?;
    let projection_count = batch_size.checked_mul(intermediate_width).ok_or(
        BurnProjectionTrainingError::ProjectionElementCountOverflow {
            batch_size: configured_batch_size,
            intermediate_width: engine.model_configuration.intermediate_width(),
        },
    )?;
    let weight_count = intermediate_width.checked_mul(model_width).ok_or(
        BurnProjectionTrainingError::WeightElementCountOverflow {
            intermediate_width: engine.model_configuration.intermediate_width(),
            model_width: engine.model_configuration.model_width(),
        },
    )?;
    let batch_dimension = u64::try_from(configured_batch_size).map_err(|_error| {
        BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
            batch_size: configured_batch_size,
            model_width: engine.model_configuration.model_width(),
        }
    })?;
    let model_dimension =
        u64::try_from(engine.model_configuration.model_width()).map_err(|_error| {
            BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
                batch_size: configured_batch_size,
                model_width: engine.model_configuration.model_width(),
            }
        })?;
    let intermediate_dimension = u64::try_from(engine.model_configuration.intermediate_width())
        .map_err(
            |_error| BurnProjectionTrainingError::IntermediateDimensionUnrepresentable {
                intermediate_width: engine.model_configuration.intermediate_width(),
            },
        )?;
    let residual_shape = TensorShape::new(&[batch_dimension, model_dimension])
        .map_err(|source| BurnProjectionTrainingError::ResultShape { source })?;
    let projection_shape = TensorShape::new(&[batch_dimension, intermediate_dimension])
        .map_err(|source| BurnProjectionTrainingError::ResultShape { source })?;
    Ok(ProjectionDimensions {
        batch_size,
        model_width,
        residual_count,
        intermediate_width,
        projection_count,
        weight_count,
        residual_shape,
        projection_shape,
    })
}

pub(in crate::engine) fn validate_residual_stream(
    residual_stream: &[f32],
    expected_count: usize,
) -> Result<(), BurnGraphError> {
    require_count(
        BurnGraphTensorRole::ResidualStream,
        expected_count,
        residual_stream.len(),
    )?;
    validate_host_values(BurnGraphTensorRole::ResidualStream, residual_stream)
}

pub(in crate::engine) fn build_first_block_projection_graph(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    dimensions: &ProjectionDimensions,
) -> Result<FirstBlockProjectionGraph, BurnProjectionTrainingError> {
    let normalization_scale = required_rank_one(engine, FIRST_BLOCK_NORMALIZATION_SCALE)?;
    let expected_weight_shape = [dimensions.intermediate_width, dimensions.model_width];
    let up_weight = required_rank_two(engine, FIRST_BLOCK_UP_WEIGHT, expected_weight_shape)?;
    let gate_weight = required_rank_two(engine, FIRST_BLOCK_GATE_WEIGHT, expected_weight_shape)?;
    let device = normalization_scale.device();
    if !device.supports_dtype(FloatDType::BF16) {
        return Err(BurnProjectionTrainingError::BFloat16Unavailable);
    }
    // Refuse the known user-controlled rank, shape, fp32-master, and device-dtype prerequisites
    // before output-typed Burn library dispatch. Resource-dependent setup refusals are retained by the
    // lazy graph and translated at its one terminal boundary.
    let rms_epsilon = engine.model_configuration.rms_epsilon() as f32;
    if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
        return Err(BurnGraphError::InvalidRmsEpsilon {
            value_bits: rms_epsilon.to_bits(),
        }
        .into());
    }

    let rms_norm = build_first_block_rms_norm_graph(
        residual_stream,
        [dimensions.batch_size, dimensions.model_width],
        &device,
        normalization_scale,
        rms_epsilon,
    );
    let up_weight = up_weight.require_grad();
    let gate_weight = gate_weight.require_grad();
    let matmul_failures = engine.projection_context();
    let up_projection = project_stored(
        rms_norm.normalized.clone(),
        up_weight.clone().cast(FloatDType::BF16).transpose(),
        matmul_failures.clone(),
    );
    let gate_projection = project_stored(
        rms_norm.normalized.clone(),
        gate_weight.clone().cast(FloatDType::BF16).transpose(),
        matmul_failures.clone(),
    );
    Ok(FirstBlockProjectionGraph {
        rms_norm,
        up_weight,
        gate_weight,
        up_projection,
        gate_projection,
        matmul_failures,
    })
}

pub(in crate::engine) fn required_rank_two(
    engine: &InitializedBurnEngine,
    canonical_name: &'static str,
    expected: [usize; 2],
) -> Result<Tensor<2>, BurnProjectionTrainingError> {
    let tensor = engine
        .parameter_registry
        .get(canonical_name)
        .ok_or_else(|| BurnParameterLookupError::Unavailable {
            canonical_name: canonical_name.to_owned(),
        })?
        .rank_two_tensor()
        .ok_or_else(|| BurnParameterLookupError::RankMismatch {
            canonical_name: canonical_name.to_owned(),
        })?;
    require_parameter_data_type(tensor.dtype(), canonical_name)?;
    let actual = tensor.dims();
    if actual != expected {
        return Err(BurnParameterLookupError::ShapeMismatch {
            canonical_name: canonical_name.to_owned(),
            expected: expected.to_vec(),
            actual: actual.to_vec(),
        }
        .into());
    }
    Ok(tensor.clone())
}

pub(in crate::engine) fn required_gradient<const RANK: usize>(
    tensor: &Tensor<RANK>,
    gradients: &Gradients,
    role: BurnGraphTensorRole,
) -> Result<Tensor<RANK>, BurnGraphError> {
    tensor
        .grad(gradients)
        .ok_or(BurnGraphError::MissingGradient { role })
}

fn required_rank_one(
    engine: &InitializedBurnEngine,
    canonical_name: &'static str,
) -> Result<Tensor<1>, BurnProjectionTrainingError> {
    let tensor = engine
        .parameter_registry
        .get(canonical_name)
        .ok_or_else(|| BurnParameterLookupError::Unavailable {
            canonical_name: canonical_name.to_owned(),
        })?
        .rank_one_tensor()
        .ok_or_else(|| BurnParameterLookupError::RankMismatch {
            canonical_name: canonical_name.to_owned(),
        })?;
    require_parameter_data_type(tensor.dtype(), canonical_name)?;
    Ok(tensor.clone())
}

fn require_parameter_data_type(
    observed: DType,
    canonical_name: &'static str,
) -> Result<(), BurnProjectionTrainingError> {
    if observed == DType::F32 {
        Ok(())
    } else {
        Err(BurnParameterLookupError::DataTypeMismatch {
            canonical_name: canonical_name.to_owned(),
            observed: format!("{observed:?}"),
        }
        .into())
    }
}
