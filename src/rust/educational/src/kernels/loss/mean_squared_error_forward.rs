//! GRAPH-001 all-element mean-squared-error forward reduction.

use crate::data_type::{Tensor, TensorView};
use kamerton_contracts::v1::TensorShape;

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_same_shape,
    store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// Reduces `sum((prediction-target)^2)/element_count` (GRAPH-001) into one fresh fp32 scalar.
///
/// The educational route traverses logical indices in row-major order, accumulates in
/// binary32, and divides by the complete element count. Prediction and target bindings are recorded
/// only after the scalar result has been constructed successfully.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if shapes, resolved storage, tensor
/// addressing, finite arithmetic, scalar construction, or cache recording is unsupported.
pub fn mean_squared_error_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<f32>, OperatorError> {
    let result = mean_squared_error_forward_raw(prediction, target, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_mean_squared_error(
        generation_id,
        batch_identity,
        invocation_identity,
        prediction,
        target,
    )?;
    Ok(result)
}

pub(crate) fn mean_squared_error_forward_raw<Element: KernelStorage>(
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<f32>, OperatorError> {
    require_same_shape(prediction, target, OperatorError::ShapeMismatch)?;
    require_profile::<Element>(execution_profile)?;
    let shape = prediction.shape();
    let element_count = native_element_count(shape)?;
    let mut complete_indices = [0_u64; TensorShape::MAXIMUM_RANK];
    let logical_indices = &mut complete_indices[..shape.rank()];
    let mut squared_error_sum = 0.0_f32;
    for _ in 0..element_count {
        let prediction_value = load_at(prediction, logical_indices)?;
        let target_value = load_at(target, logical_indices)?;
        let error = store::<f32>(prediction_value - target_value)?;
        let squared_error = store::<f32>(error * error)?;
        squared_error_sum = store::<f32>(squared_error_sum + squared_error)?;
        advance_logical_index(shape, logical_indices);
    }
    let denominator = element_count as f32;
    let loss = store::<f32>(squared_error_sum / denominator)?;
    let scalar_shape = TensorShape::new(&[]).map_err(|_| OperatorError::ExtentOverflow)?;
    Tensor::new(vec![loss], scalar_shape).map_err(|_| OperatorError::ExtentOverflow)
}
