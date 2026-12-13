//! Gain-only GRAPH-001 RMSNorm reverse evaluation.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    load_at, require_profile, require_rank, reserve_result, store, zeroed_binary32_result,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// Fresh compute-mode input and binary32 gain gradients from RMSNorm reverse evaluation.
#[derive(Clone, Debug)]
pub struct RmsNormBackwardResult<Element: KernelStorage> {
    input_gradient: Tensor<Element>,
    normalization_scale_gradient: Tensor<f32>,
}

impl<Element: KernelStorage> RmsNormBackwardResult<Element> {
    /// Returns the fresh compute-mode residual-stream gradient.
    #[must_use]
    pub const fn input_gradient(&self) -> &Tensor<Element> {
        &self.input_gradient
    }

    /// Returns the fresh binary32 normalization-scale gradient.
    #[must_use]
    pub const fn normalization_scale_gradient(&self) -> &Tensor<f32> {
        &self.normalization_scale_gradient
    }

    pub(crate) fn into_parts(self) -> (Tensor<Element>, Tensor<f32>) {
        (self.input_gradient, self.normalization_scale_gradient)
    }
}

/// Evaluates the gain-only RMSNorm derivative using a retained binary32 inverse statistic.
///
/// Reductions traverse feature and batch indices in ascending order. The residual-stream gradient
/// stores in the compute representation; the learned scale gradient remains binary32.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing either result if rank, dimensions, resolved
/// storage, retained-statistic validation, finite-value validation, or result allocation fails,
/// or if the exact matching forward cache entry is stale, missing, or already consumed.
pub fn rms_norm_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    inverse_root_mean_square: &TensorView<'_, f32>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<RmsNormBackwardResult<Element>, OperatorError> {
    let result = rms_norm_backward_raw(
        residual_stream,
        normalization_scale,
        result_gradient,
        inverse_root_mean_square,
        execution_profile,
    )?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_rms_norm(
        generation_id,
        batch_identity,
        invocation_identity,
        residual_stream,
        normalization_scale,
        inverse_root_mean_square,
    )?;
    Ok(result)
}

pub(crate) fn rms_norm_backward_raw<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    inverse_root_mean_square: &TensorView<'_, f32>,
    execution_profile: EducationalExecutionProfile,
) -> Result<RmsNormBackwardResult<Element>, OperatorError> {
    let [batch_size, model_width] = require_shapes(
        residual_stream,
        normalization_scale,
        result_gradient,
        inverse_root_mean_square,
    )?;
    require_profile::<Element>(execution_profile)?;
    let mut input_gradient = reserve_result(residual_stream.shape())?;
    let mut normalization_scale_gradient = zeroed_binary32_result(normalization_scale.shape())?;
    let model_width_binary32 = model_width as f32;
    let mut activation_index = [0_u64; 2];
    let mut normalization_scale_index = [0_u64; 1];
    let mut inverse_root_mean_square_index = [0_u64; 1];

    for batch_index in 0..batch_size {
        activation_index[0] = batch_index;
        inverse_root_mean_square_index[0] = batch_index;
        let inverse_root_mean_square_value =
            load_at(inverse_root_mean_square, &inverse_root_mean_square_index)?;
        let normalized_gradient_projection = compute_projection(
            residual_stream,
            normalization_scale,
            result_gradient,
            batch_index,
            model_width,
            model_width_binary32,
        )?;
        let inverse_root_mean_square_squared =
            inverse_root_mean_square_value * inverse_root_mean_square_value;
        let inverse_root_mean_square_cubed =
            inverse_root_mean_square_squared * inverse_root_mean_square_value;
        store::<f32>(inverse_root_mean_square_cubed)?;

        for model_feature_index in 0..model_width {
            activation_index[1] = model_feature_index;
            normalization_scale_index[0] = model_feature_index;
            let result_gradient_value = load_at(result_gradient, &activation_index)?;
            let normalization_scale_value =
                load_at(normalization_scale, &normalization_scale_index)?;
            let residual_stream_value = load_at(residual_stream, &activation_index)?;
            // GRAPH-001: d_input = (d_result*gain)*r - (input*r^3)*mean(d_result*gain*input).
            // d_gain = sum_batch((d_result*input)*r); r is the retained inverse RMS.
            let scaled_result_gradient = result_gradient_value * normalization_scale_value;
            let projected_residual_stream = (residual_stream_value
                * inverse_root_mean_square_cubed)
                * normalized_gradient_projection;
            input_gradient.push(store(
                (scaled_result_gradient * inverse_root_mean_square_value)
                    - projected_residual_stream,
            )?);

            let normalization_scale_gradient_contribution =
                (result_gradient_value * residual_stream_value) * inverse_root_mean_square_value;
            let native_model_feature_index =
                usize::try_from(model_feature_index).map_err(|_| OperatorError::ExtentOverflow)?;
            normalization_scale_gradient[native_model_feature_index] +=
                normalization_scale_gradient_contribution;
        }
    }

    for normalization_scale_gradient_value in &mut normalization_scale_gradient {
        *normalization_scale_gradient_value = store(*normalization_scale_gradient_value)?;
    }
    Ok(RmsNormBackwardResult {
        input_gradient: Tensor::new(input_gradient, residual_stream.shape().clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        normalization_scale_gradient: Tensor::new(
            normalization_scale_gradient,
            normalization_scale.shape().clone(),
        )
        .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}

fn compute_projection<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    batch_index: u64,
    model_width: u64,
    model_width_binary32: f32,
) -> Result<f32, OperatorError> {
    let mut activation_index = [batch_index, 0_u64];
    let mut normalization_scale_index = [0_u64; 1];
    let mut normalized_gradient_projection_sum = 0.0_f32;
    for model_feature_index in 0..model_width {
        activation_index[1] = model_feature_index;
        normalization_scale_index[0] = model_feature_index;
        let result_gradient_value = load_at(result_gradient, &activation_index)?;
        let normalization_scale_value = load_at(normalization_scale, &normalization_scale_index)?;
        let residual_stream_value = load_at(residual_stream, &activation_index)?;
        let scaled_result_gradient = result_gradient_value * normalization_scale_value;
        normalized_gradient_projection_sum += scaled_result_gradient * residual_stream_value;
    }
    store(normalized_gradient_projection_sum / model_width_binary32)
}

fn require_shapes<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    inverse_root_mean_square: &TensorView<'_, f32>,
) -> Result<[u64; 2], OperatorError> {
    require_rank(residual_stream, 2)?;
    require_rank(normalization_scale, 1)?;
    require_rank(result_gradient, 2)?;
    require_rank(inverse_root_mean_square, 1)?;
    let [batch_size, model_width] = residual_stream.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [result_gradient_batch_size, result_gradient_width] = result_gradient.shape().dimensions()
    else {
        return Err(OperatorError::RankMismatch);
    };
    let [normalization_scale_width] = normalization_scale.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [inverse_root_mean_square_batch_size] = inverse_root_mean_square.shape().dimensions()
    else {
        return Err(OperatorError::RankMismatch);
    };
    if batch_size != result_gradient_batch_size
        || model_width != result_gradient_width
        || model_width != normalization_scale_width
        || batch_size != inverse_root_mean_square_batch_size
    {
        return Err(OperatorError::DimensionMismatch);
    }
    Ok([*batch_size, *model_width])
}
