//! One resident bfloat16 RMSNorm training segment on Burn's ROCm route.

use burn::tensor::{Bool, DType, FloatDType};
use kamerton_configuration::NumericDataType;

#[cfg(test)]
use crate::BurnGraphError;
#[cfg(test)]
use crate::BurnGraphTensorRole;
#[cfg(test)]
use crate::host_boundary::{require_count, validate_host_values};

use super::InitializedBurnEngine;

#[path = "rms_norm_training/boundary.rs"]
mod boundary;
#[path = "rms_norm_training/error.rs"]
mod error;
#[cfg(test)]
#[path = "rms_norm_training/segment.rs"]
mod segment;
#[cfg(test)]
use segment::{assemble_result, read_terminal, reverse_graph};
#[cfg(test)]
#[path = "rms_norm_training/result.rs"]
mod result;

#[cfg(test)]
use boundary::BOUNDARY_TENSOR_COUNT;
pub(super) use boundary::{read_bfloat16_values, read_binary32_values, require_finite_rows};
#[cfg(test)]
pub(super) use boundary::{require_dtype, upload_bfloat16_matrix};
pub use error::BurnRmsNormTrainingError;
#[cfg(test)]
pub use result::BurnRmsNormTrainingResult;

#[cfg(test)]
const FIRST_BLOCK_NORMALIZATION_SCALE: &str = "blocks.00000000.normalization_scale";

// Ordinary graph callers retain the stored activation only. The readback witness below is a
// distinct test-only layout, not conditional fields hidden in the production graph record.
#[cfg(not(test))]
pub(super) struct FirstBlockRmsNormGraph {
    pub(super) normalized: burn::tensor::Tensor<2>,
    /// Mean square plus epsilon, one value for each row.
    pub(super) root_argument: burn::tensor::Tensor<2>,
}

#[cfg(test)]
pub(super) struct FirstBlockRmsNormGraph {
    pub(super) residual_stream: burn::tensor::Tensor<2>,
    pub(super) normalization_scale: burn::tensor::Tensor<1>,
    pub(super) normalized: burn::tensor::Tensor<2>,
    pub(super) mean_square: burn::tensor::Tensor<2>,
    pub(super) root_argument: burn::tensor::Tensor<2>,
    pub(super) inverse_root_mean_square: burn::tensor::Tensor<2>,
}

impl FirstBlockRmsNormGraph {
    /// Tells for each row whether its statistics are finite; NaN is below no number.
    pub(super) fn finite_rows(&self) -> burn::tensor::Tensor<2, Bool> {
        self.root_argument
            .clone()
            .without_autodiff()
            .lower_elem(f32::INFINITY)
    }
}

/// Executes the first block's RMSNorm forward and reverse on resident Burn ROCm tensors.
///
/// The public fp32 inputs are rounded once into bfloat16 device storage. RMS statistics and the
/// normalization interior remain fp32. The learned scale master remains fp32, while its compute
/// operand is rounded to bfloat16 and widened exactly for the interior; its gradient remains fp32.
/// The normalized activation is stored once as bfloat16; the output-gradient seed is likewise
/// stored as bfloat16; Burn autodiff then stores the residual-stream gradient as bfloat16 and the
/// scale gradient as fp32. Widening a stored bfloat16 value into fp32 is exact.
///
/// No tensor is read while the phase is live. After backward completes, the five declared public
/// outputs leave the tape on device and one Burn transaction synchronizes and reads them together.
/// The engine and immutable parameter registry are not mutated, so every refusal leaves their
/// generation unchanged.
///
/// This is one unregistered graph segment, not a whole-graph, optimizer, conformance, kernel-
/// selection, attestation, runner, or artifact-publication claim.
///
/// # Errors
///
/// Returns a typed route, dtype, parameter, boundary, nonfinite, missing-gradient, or shape refusal
/// without publishing a partial result.
#[cfg(test)]
pub fn execute_first_block_rms_norm_bf16_training_unregistered(
    engine: &InitializedBurnEngine,
    residual_stream: &[f32],
    result_gradient: &[f32],
) -> Result<BurnRmsNormTrainingResult, BurnRmsNormTrainingError> {
    require_selected_runtime_route(engine)?;
    require_bfloat16_execution(engine)?;
    let (batch_size, model_width, element_count) = dimensions(engine)?;
    require_count(
        BurnGraphTensorRole::ResidualStream,
        element_count,
        residual_stream.len(),
    )?;
    require_count(
        BurnGraphTensorRole::ResultGradient,
        element_count,
        result_gradient.len(),
    )?;
    validate_host_values(BurnGraphTensorRole::ResidualStream, residual_stream)?;
    validate_host_values(BurnGraphTensorRole::ResultGradient, result_gradient)?;

    let normalization_scale = engine
        .parameter_registry
        .get(FIRST_BLOCK_NORMALIZATION_SCALE)
        .ok_or(BurnRmsNormTrainingError::ParameterUnavailable {
            canonical_name: FIRST_BLOCK_NORMALIZATION_SCALE,
        })?
        .rank_one_tensor()
        .ok_or(BurnRmsNormTrainingError::ParameterRankMismatch {
            canonical_name: FIRST_BLOCK_NORMALIZATION_SCALE,
        })?;
    if normalization_scale.dtype() != DType::F32 {
        return Err(BurnRmsNormTrainingError::ParameterDataTypeMismatch {
            canonical_name: FIRST_BLOCK_NORMALIZATION_SCALE,
            observed: format!("{:?}", normalization_scale.dtype()),
        });
    }
    let device = normalization_scale.device();
    if !device.supports_dtype(FloatDType::BF16) {
        return Err(BurnRmsNormTrainingError::BFloat16Unavailable);
    }

    let rms_epsilon = engine.model_configuration.rms_epsilon() as f32;
    if !rms_epsilon.is_finite() || rms_epsilon <= 0.0 {
        return Err(BurnGraphError::InvalidRmsEpsilon {
            value_bits: rms_epsilon.to_bits(),
        }
        .into());
    }

    let graph = build_first_block_rms_norm_graph(
        residual_stream,
        [batch_size, model_width],
        &device,
        normalization_scale.clone(),
        rms_epsilon,
    );
    let gradients = reverse_graph(&graph, result_gradient, [batch_size, model_width], &device)?;
    let boundary = read_terminal(graph, gradients)?;
    assemble_result(engine, (batch_size, model_width, element_count), boundary)
}

pub(super) fn require_selected_runtime_route(
    engine: &InitializedBurnEngine,
) -> Result<(), BurnRmsNormTrainingError> {
    if engine.uses_selected_runtime() {
        Ok(())
    } else {
        Err(BurnRmsNormTrainingError::WrongRuntimeRoute)
    }
}

pub(super) fn require_execution_data_types(
    engine: &InitializedBurnEngine,
) -> Result<(), BurnRmsNormTrainingError> {
    let execution = &engine.execution_configuration;
    let master = execution.master_data_type();
    let compute = execution.compute_data_type();
    let accumulation = execution.accumulation_data_type();
    let storage = execution.storage_data_type();
    if master == NumericDataType::Float32
        && (compute == NumericDataType::Bfloat16
            || (compute == NumericDataType::Float32 && !engine.uses_rocm_runtime()))
        && accumulation == NumericDataType::Float32
        && storage == compute
    {
        Ok(())
    } else {
        Err(BurnRmsNormTrainingError::ExecutionDataTypeMismatch {
            master,
            compute,
            accumulation,
            storage,
        })
    }
}

/// The named BF16-only segment APIs cannot silently replace an FP32 model's stores.
#[cfg(test)]
pub(super) fn require_bfloat16_execution(
    engine: &InitializedBurnEngine,
) -> Result<(), BurnRmsNormTrainingError> {
    require_execution_data_types(engine)?;
    let execution = &engine.execution_configuration;
    if execution.compute_data_type() == NumericDataType::Bfloat16 {
        Ok(())
    } else {
        Err(BurnRmsNormTrainingError::ExecutionDataTypeMismatch {
            master: execution.master_data_type(),
            compute: execution.compute_data_type(),
            accumulation: execution.accumulation_data_type(),
            storage: execution.storage_data_type(),
        })
    }
}

#[cfg(test)]
pub(super) fn dimensions(
    engine: &InitializedBurnEngine,
) -> Result<(usize, usize, usize), BurnRmsNormTrainingError> {
    let model = engine.model_configuration;
    let workload = engine.require_workload()?;
    let batch_size = usize::try_from(workload.batch_size()).map_err(|_error| {
        BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
            batch_size: workload.batch_size(),
            model_width: model.model_width(),
        }
    })?;
    let model_width = usize::try_from(model.model_width()).map_err(|_error| {
        BurnRmsNormTrainingError::ModelDimensionUnrepresentable {
            batch_size: workload.batch_size(),
            model_width: model.model_width(),
        }
    })?;
    let element_count = batch_size.checked_mul(model_width).ok_or(
        BurnRmsNormTrainingError::ModelElementCountOverflow {
            batch_size: workload.batch_size(),
            model_width: model.model_width(),
        },
    )?;
    Ok((batch_size, model_width, element_count))
}

#[cfg(test)]
pub(super) fn build_first_block_rms_norm_graph(
    residual_stream: &[f32],
    shape: [usize; 2],
    device: &burn::tensor::Device,
    normalization_scale: burn::tensor::Tensor<1>,
    rms_epsilon: f32,
) -> FirstBlockRmsNormGraph {
    let residual_stream = upload_bfloat16_matrix(residual_stream, shape, device).require_grad();
    let normalization_scale = normalization_scale.require_grad();
    build_stored_rms_norm_graph(residual_stream, normalization_scale, rms_epsilon)
}

#[cfg(test)]
pub(super) fn build_stored_rms_norm_graph(
    residual_stream: burn::tensor::Tensor<2>,
    normalization_scale: burn::tensor::Tensor<1>,
    rms_epsilon: f32,
) -> FirstBlockRmsNormGraph {
    build_stored_rms_norm_graph_with_prepared_scale(
        residual_stream,
        normalization_scale,
        rms_epsilon,
        RmsPreparation::default(),
    )
}

#[derive(Default)]
pub(super) struct RmsPreparation<'a> {
    pub(super) cache: Option<&'a mut super::activation_cache_tape::CacheTape>,
    pub(super) prefix: &'a str,
    pub(super) scale: Option<super::cached_primitives::PreparedVector>,
}

pub(super) fn build_stored_rms_norm_graph_with_prepared_scale(
    residual_stream: burn::tensor::Tensor<2>,
    normalization_scale: burn::tensor::Tensor<1>,
    rms_epsilon: f32,
    preparation: RmsPreparation<'_>,
) -> FirstBlockRmsNormGraph {
    let RmsPreparation {
        mut cache,
        prefix,
        scale,
    } = preparation;
    let storage_dtype = if residual_stream.dtype() == DType::BF16 {
        FloatDType::BF16
    } else {
        FloatDType::F32
    };
    let wide_residual_stream = residual_stream.clone().cast(FloatDType::F32);
    let super::cached_primitives::PreparedVector {
        stored: stored_normalization_scale,
        wide: compute_normalization_scale,
    } = scale.unwrap_or_else(|| {
        super::cached_primitives::parameter_round_in(normalization_scale.clone(), storage_dtype)
    });
    // GRAPH-001 RMSNorm: mean_square = mean_features(residual_stream^2),
    // inverse_root_mean_square = 1/sqrt(mean_square + rms_epsilon),
    // normalized = store((residual_stream * inverse_root_mean_square) * scale).
    // NUMERICS-001: the interior stays FP32; only the normalized output takes storage dtype.
    let squared = wide_residual_stream.clone().square();
    let mean_square = squared.clone().mean_dim(1);
    let shifted = mean_square.clone().add_scalar(rms_epsilon);
    let root = shifted.clone().sqrt();
    let inverse_root_mean_square = root.clone().recip();
    let scaled = wide_residual_stream.clone() * inverse_root_mean_square.clone();
    let normalized_wide = scaled.clone() * compute_normalization_scale.clone().unsqueeze::<2>();
    let normalized = normalized_wide.clone().cast(storage_dtype);
    if let Some(cache) = cache.as_mut() {
        cache.vector(
            &format!("{prefix}.compute_scale"),
            &stored_normalization_scale,
        );
        cache.vector(
            &format!("{prefix}.compute_scale_wide"),
            &compute_normalization_scale,
        );
        for (suffix, tensor) in [
            ("wide_input", &wide_residual_stream),
            ("squared", &squared),
            ("mean_square", &mean_square),
            ("shifted", &shifted),
            ("root", &root),
            ("inverse_root_mean_square", &inverse_root_mean_square),
            ("scaled", &scaled),
            ("normalized_wide", &normalized_wide),
            ("normalized", &normalized),
        ] {
            cache.matrix(&format!("{prefix}.{suffix}"), tensor);
        }
    }
    FirstBlockRmsNormGraph {
        #[cfg(test)]
        residual_stream,
        #[cfg(test)]
        normalization_scale,
        normalized,
        #[cfg(test)]
        mean_square,
        root_argument: shifted,
        #[cfg(test)]
        inverse_root_mean_square,
    }
}
