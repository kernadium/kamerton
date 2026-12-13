//! Branch-stable GRAPH-001 SiLU forward evaluation.

use crate::data_type::Tensor;

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, reserve_result, store,
};
use super::super::{
    ActivationCacheInvocation, ActivationCachePort, EducationalExecutionProfile, KernelStorage,
    OperatorError,
};
use super::stable_sigmoid::stable_sigmoid;

/// Evaluates `silu_gate = gate_projection * sigmoid(gate_projection)` in binary32.
///
/// The sign-selected sigmoid formula avoids exponential overflow. Each finite result stores once
/// into the resolved compute representation, while arbitrary admitted view layouts are read in
/// logical row-major order.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if the resolved profile, input value,
/// result extent, store, or authenticated cache recording is unsupported.
pub fn silu_forward<Element: KernelStorage, Cache: ActivationCachePort>(
    gate_projection: &crate::data_type::TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    let result = silu_forward_raw(gate_projection, execution_profile)?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.record_silu(
        generation_id,
        batch_identity,
        invocation_identity,
        gate_projection,
    )?;
    Ok(result)
}

pub(crate) fn silu_forward_raw<Element: KernelStorage>(
    gate_projection: &crate::data_type::TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    require_profile::<Element>(execution_profile)?;
    let shape = gate_projection.shape();
    let element_count = native_element_count(shape)?;
    let mut result = reserve_result(shape)?;
    let mut complete_indices = [0_u64; 8];
    let logical_indices = &mut complete_indices[..shape.rank()];
    for _ in 0..element_count {
        let gate_projection_value = load_at(gate_projection, logical_indices)?;
        let sigmoid_gate_value = stable_sigmoid(gate_projection_value);
        result.push(store(gate_projection_value * sigmoid_gate_value)?);
        advance_logical_index(shape, logical_indices);
    }
    Tensor::new(result, shape.clone()).map_err(|_| OperatorError::ExtentOverflow)
}
