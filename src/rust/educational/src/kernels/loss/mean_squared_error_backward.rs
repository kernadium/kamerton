//! GRAPH-001 all-element mean-squared-error reverse evaluation.

use crate::data_type::{Tensor, TensorView};
use kamerton_contracts::v1::TensorShape;

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_same_shape,
    reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};

/// Produces the fresh compute-mode prediction gradient for one matching forward invocation.
///
/// The derivative is `loss_gradient * 2 * (prediction - target) / element_count`. The upstream
/// loss gradient remains a rank-zero fp32 scalar while the result rounds to the resolved compute
/// storage after every logical element has been evaluated in deterministic row-major order.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if shapes, resolved storage, tensor
/// addressing, finite arithmetic, result allocation, or forward-cache authentication fails.
pub fn mean_squared_error_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    loss_gradient: &TensorView<'_, f32>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let result =
        mean_squared_error_backward_raw(prediction, target, loss_gradient, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_mean_squared_error(
        generation_id,
        batch_identity,
        invocation_identity,
        prediction,
        target,
    )?;
    Ok(result)
}

pub(crate) fn mean_squared_error_backward_raw<Element: KernelStorage>(
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    loss_gradient: &TensorView<'_, f32>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    require_same_shape(prediction, target, OperatorError::ShapeMismatch)?;
    if loss_gradient.shape().rank() != 0 {
        return Err(OperatorError::ShapeMismatch);
    }
    require_profile::<Element>(execution_profile)?;
    let shape = prediction.shape();
    let element_count = native_element_count(shape)?;
    let denominator = element_count as f32;
    let upstream_gradient = load_at(loss_gradient, &[])?;
    let mut prediction_gradient = reserve_result(shape)?;
    let mut complete_indices = [0_u64; TensorShape::MAXIMUM_RANK];
    let logical_indices = &mut complete_indices[..shape.rank()];
    for _ in 0..element_count {
        let prediction_value = load_at(prediction, logical_indices)?;
        let target_value = load_at(target, logical_indices)?;
        let error = store::<f32>(prediction_value - target_value)?;
        let local_gradient = store::<f32>((2.0_f32 * error) / denominator)?;
        prediction_gradient.push(store(local_gradient * upstream_gradient)?);
        advance_logical_index(shape, logical_indices);
    }
    Tensor::new(prediction_gradient, shape.clone()).map_err(|_| OperatorError::ExtentOverflow)
}
