//! Compound raw-gate GRAPH-001 SwiGLU with one gated-activation store.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_rank,
    require_same_shape, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};
use super::stable_sigmoid::stable_sigmoid;

/// Evaluates `up * (gate * sigmoid(gate))` from the two retained raw projections.
///
/// GRAPH-001 makes sigmoid and SiLU internal algebra, not compute-mode stores.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if rank, dimensions, resolved storage,
/// finite-value validation, result extent, store validation, or authenticated cache recording
/// fails.
pub fn swiglu_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    up_projection: &TensorView<'_, Element>,
    gate_projection: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let result = swiglu_forward_raw(up_projection, gate_projection, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_swiglu(
        generation_id,
        batch_identity,
        invocation_identity,
        up_projection,
        gate_projection,
    )?;
    Ok(result)
}

pub(crate) fn swiglu_forward_raw<Element: KernelStorage>(
    up_projection: &TensorView<'_, Element>,
    gate_projection: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    require_rank(up_projection, 2)?;
    require_rank(gate_projection, 2)?;
    require_same_shape(
        up_projection,
        gate_projection,
        OperatorError::DimensionMismatch,
    )?;
    require_profile::<Element>(execution_profile)?;
    let shape = up_projection.shape();
    let element_count = native_element_count(shape)?;
    let mut gated_activation = reserve_result(shape)?;
    let mut logical_indices = [0_u64; 2];
    for _ in 0..element_count {
        let up_projection_value = load_at(up_projection, &logical_indices)?;
        let gate_projection_value = load_at(gate_projection, &logical_indices)?;
        // GRAPH-001: gated_activation = up*(gate*sigmoid(gate)); only the result stores.
        let sigmoid_gate = stable_sigmoid(gate_projection_value);
        let silu_gate = gate_projection_value * sigmoid_gate;
        gated_activation.push(store(up_projection_value * silu_gate)?);
        advance_logical_index(shape, &mut logical_indices);
    }
    Tensor::new(gated_activation, shape.clone()).map_err(|_| OperatorError::ExtentOverflow)
}
