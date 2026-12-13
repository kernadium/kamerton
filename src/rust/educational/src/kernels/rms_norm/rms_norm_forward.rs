//! Gain-only GRAPH-001 RMSNorm forward evaluation.

use crate::data_type::{Tensor, TensorView};
use kamerton_contracts::v1::TensorShape;

use super::super::tensor_mechanics::{
    index_2d, load_at, require_profile, require_rank, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// One normalized activation and the binary32 statistics retained for reverse evaluation.
#[derive(Clone, Debug)]
pub struct RmsNormForwardResult<Element: KernelStorage> {
    normalized: Tensor<Element>,
    mean_square: Tensor<f32>,
    inverse_root_mean_square: Tensor<f32>,
}

impl<Element: KernelStorage> RmsNormForwardResult<Element> {
    pub(crate) const fn restore(
        normalized: Tensor<Element>,
        mean_square: Tensor<f32>,
        inverse_root_mean_square: Tensor<f32>,
    ) -> Self {
        Self {
            normalized,
            mean_square,
            inverse_root_mean_square,
        }
    }

    /// Returns the fresh compute-mode normalized activation.
    #[must_use]
    pub const fn normalized(&self) -> &Tensor<Element> {
        &self.normalized
    }

    /// Returns the fresh binary32 mean-square statistic for each row.
    #[must_use]
    pub const fn mean_square(&self) -> &Tensor<f32> {
        &self.mean_square
    }

    /// Returns the fresh binary32 inverse-root-mean-square statistic for each row.
    #[must_use]
    pub const fn inverse_root_mean_square(&self) -> &Tensor<f32> {
        &self.inverse_root_mean_square
    }
}

/// Evaluates gain-only RMSNorm with ascending binary32 statistics and one activation store.
///
/// For each row, this computes `mean(residual^2)`, then
/// `inverse_root_mean_square = 1 / sqrt(mean_square + rms_epsilon)`, and finally
/// `normalized = residual * inverse_root_mean_square * normalization_scale`.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing any result if rank, dimensions, `rms_epsilon`,
/// resolved storage, finite-value validation, result extent, store validation, or authenticated
/// cache recording fails.
pub fn rms_norm_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    rms_epsilon: f64,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<RmsNormForwardResult<Element>, OperatorError> {
    let result = rms_norm_forward_raw(
        residual_stream,
        normalization_scale,
        rms_epsilon,
        execution_profile,
    )?;
    let inverse_root_mean_square = result
        .inverse_root_mean_square()
        .view()
        .map_err(|_| OperatorError::UnsupportedViewOrDType)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_rms_norm(
        generation_id,
        batch_identity,
        invocation_identity,
        residual_stream,
        normalization_scale,
        &inverse_root_mean_square,
    )?;
    Ok(result)
}

pub(crate) fn rms_norm_forward_raw<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
    rms_epsilon: f64,
    execution_profile: EducationalExecutionProfile,
) -> Result<RmsNormForwardResult<Element>, OperatorError> {
    let [batch_size, model_width] = require_shapes(residual_stream, normalization_scale)?;
    let compute_rms_epsilon = require_compute_rms_epsilon(rms_epsilon)?;
    require_profile::<Element>(execution_profile)?;

    let statistic_shape =
        TensorShape::new(&[batch_size]).map_err(|_| OperatorError::ExtentOverflow)?;
    let mut normalized = reserve_result(residual_stream.shape())?;
    let mut mean_square = reserve_result(&statistic_shape)?;
    let mut inverse_root_mean_square = reserve_result(&statistic_shape)?;
    let model_width_binary32 = model_width as f32;
    let mut residual_stream_index = [0_u64; 2];
    let mut normalization_scale_index = [0_u64; 1];
    for batch_index in 0..batch_size {
        residual_stream_index[0] = batch_index;
        let mut residual_square_sum = 0.0_f32;
        for model_feature_index in 0..model_width {
            residual_stream_index[1] = model_feature_index;
            let residual_stream_value = load_at(residual_stream, &residual_stream_index)?;
            residual_square_sum += residual_stream_value * residual_stream_value;
        }
        store::<f32>(residual_square_sum)?;
        let mean_square_value = residual_square_sum / model_width_binary32;
        let root_argument = mean_square_value + compute_rms_epsilon;
        store::<f32>(root_argument)?;
        let inverse_root_mean_square_value = 1.0_f32 / root_argument.sqrt();
        mean_square.push(store(mean_square_value)?);
        inverse_root_mean_square.push(store(inverse_root_mean_square_value)?);

        for model_feature_index in 0..model_width {
            residual_stream_index[1] = model_feature_index;
            normalization_scale_index[0] = model_feature_index;
            let residual_stream_value = load_at(residual_stream, &residual_stream_index)?;
            let normalization_scale_value =
                load_at(normalization_scale, &normalization_scale_index)?;
            let normalized_value = (residual_stream_value * inverse_root_mean_square_value)
                * normalization_scale_value;
            let destination_index = index_2d(batch_index, model_feature_index, model_width)?;
            debug_assert_eq!(destination_index, normalized.len());
            normalized.push(store(normalized_value)?);
        }
    }

    Ok(RmsNormForwardResult {
        normalized: Tensor::new(normalized, residual_stream.shape().clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        mean_square: Tensor::new(mean_square, statistic_shape.clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        inverse_root_mean_square: Tensor::new(inverse_root_mean_square, statistic_shape)
            .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}

fn require_shapes<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    normalization_scale: &TensorView<'_, Element>,
) -> Result<[u64; 2], OperatorError> {
    require_rank(residual_stream, 2)?;
    require_rank(normalization_scale, 1)?;
    let [batch_size, model_width] = residual_stream.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [normalization_scale_width] = normalization_scale.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if model_width != normalization_scale_width {
        return Err(OperatorError::DimensionMismatch);
    }
    Ok([*batch_size, *model_width])
}

fn require_compute_rms_epsilon(rms_epsilon: f64) -> Result<f32, OperatorError> {
    let compute_rms_epsilon = rms_epsilon as f32;
    if rms_epsilon.is_finite()
        && rms_epsilon > 0.0_f64
        && compute_rms_epsilon.is_finite()
        && compute_rms_epsilon > 0.0_f32
    {
        Ok(compute_rms_epsilon)
    } else {
        Err(OperatorError::InvalidEpsilon)
    }
}
