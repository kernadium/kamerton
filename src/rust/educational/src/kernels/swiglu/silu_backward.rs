//! Branch-stable GRAPH-001 SiLU reverse evaluation.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_same_shape,
    reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};
use super::stable_sigmoid::stable_sigmoid;

/// Evaluates the SiLU input gradient from the retained gate projection.
///
/// The derivative is `sigmoid_gate + gate_projection * sigmoid_gate * (1 - sigmoid_gate)`.
/// The incoming result gradient loads from its declared compute representation. All operations use
/// the same sign-stable sigmoid branches as [`super::silu_forward::silu_forward()`], followed by this operation's
/// declared resolved compute-mode output store.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if shapes, resolved storage, finite-value
/// validation, result extent, or store validation fails, or if the exact matching forward cache
/// entry is stale, missing, or already consumed.
pub fn silu_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    gate_projection: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let result = silu_backward_raw(gate_projection, result_gradient, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_silu(
        generation_id,
        batch_identity,
        invocation_identity,
        gate_projection,
    )?;
    Ok(result)
}

pub(crate) fn silu_backward_raw<Element: KernelStorage>(
    gate_projection: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    require_same_shape(
        gate_projection,
        result_gradient,
        OperatorError::ShapeMismatch,
    )?;
    require_profile::<Element>(execution_profile)?;
    let shape = gate_projection.shape();
    let element_count = native_element_count(shape)?;
    let mut input_gradient = reserve_result(shape)?;
    let mut complete_indices = [0_u64; 8];
    let logical_indices = &mut complete_indices[..shape.rank()];
    for _ in 0..element_count {
        let gate_projection_value = load_at(gate_projection, logical_indices)?;
        let result_gradient_value = load_at(result_gradient, logical_indices)?;
        let sigmoid_gate_value = stable_sigmoid(gate_projection_value);
        let derivative_correction =
            (gate_projection_value * sigmoid_gate_value) * (1.0_f32 - sigmoid_gate_value);
        let silu_derivative = sigmoid_gate_value + derivative_correction;
        input_gradient.push(store(result_gradient_value * silu_derivative)?);
        advance_logical_index(shape, logical_indices);
    }
    Tensor::new(input_gradient, shape.clone()).map_err(|_| OperatorError::ExtentOverflow)
}
