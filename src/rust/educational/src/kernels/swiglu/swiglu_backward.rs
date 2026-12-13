//! Compound GRAPH-001 SwiGLU reverse evaluation over retained raw projections.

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

/// Two fresh gradients produced by one SwiGLU reverse evaluation.
#[derive(Clone, Debug)]
pub struct SwiGluBackwardResult<Element: KernelStorage> {
    up_projection_gradient: Tensor<Element>,
    gate_projection_gradient: Tensor<Element>,
}

impl<Element: KernelStorage> SwiGluBackwardResult<Element> {
    /// Returns the fresh gradient with respect to the up projection.
    #[must_use]
    pub const fn up_projection_gradient(&self) -> &Tensor<Element> {
        &self.up_projection_gradient
    }

    /// Returns the fresh gradient with respect to the raw gate projection.
    #[must_use]
    pub const fn gate_projection_gradient(&self) -> &Tensor<Element> {
        &self.gate_projection_gradient
    }

    pub(crate) fn into_parts(self) -> (Tensor<Element>, Tensor<Element>) {
        (self.up_projection_gradient, self.gate_projection_gradient)
    }
}

/// Evaluates the two declared SwiGLU branch-gradient stores.
///
/// GRAPH-001 retains raw up/gate projections and recomputes sigmoid locally.
/// The SiLU derivative and its incoming product remain native binary32 algebra; only the
/// final up-projection and gate-projection gradients store in the resolved representation.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing either result if rank, dimensions, resolved
/// storage, finite-value validation, result extent, or store validation fails, or if the exact
/// matching forward cache entry is stale, missing, or already consumed.
pub fn swiglu_backward<Element: KernelStorage, Cache: ActivationCachePort>(
    up_projection: &TensorView<'_, Element>,
    gate_projection: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    activation_cache_invocation: ActivationCacheInvocation<'_, Cache>,
    execution_profile: EducationalExecutionProfile,
) -> Result<SwiGluBackwardResult<Element>, OperatorError> {
    let result = swiglu_backward_raw(
        up_projection,
        gate_projection,
        result_gradient,
        execution_profile,
    )?;
    let (activation_cache, generation_id, batch_identity, invocation_identity) =
        activation_cache_invocation.into_parts();
    activation_cache.consume_swiglu(
        generation_id,
        batch_identity,
        invocation_identity,
        up_projection,
        gate_projection,
    )?;
    Ok(result)
}

pub(crate) fn swiglu_backward_raw<Element: KernelStorage>(
    up_projection: &TensorView<'_, Element>,
    gate_projection: &TensorView<'_, Element>,
    result_gradient: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<SwiGluBackwardResult<Element>, OperatorError> {
    require_rank(up_projection, 2)?;
    require_rank(gate_projection, 2)?;
    require_rank(result_gradient, 2)?;
    require_same_shape(
        up_projection,
        gate_projection,
        OperatorError::DimensionMismatch,
    )?;
    require_same_shape(
        up_projection,
        result_gradient,
        OperatorError::DimensionMismatch,
    )?;
    require_profile::<Element>(execution_profile)?;
    let shape = up_projection.shape();
    let element_count = native_element_count(shape)?;
    let mut up_projection_gradient = reserve_result(shape)?;
    let mut gate_projection_gradient = reserve_result(shape)?;
    let mut logical_indices = [0_u64; 2];
    for _ in 0..element_count {
        let up_projection_value = load_at(up_projection, &logical_indices)?;
        let gate_projection_value = load_at(gate_projection, &logical_indices)?;
        let result_gradient_value = load_at(result_gradient, &logical_indices)?;
        // GRAPH-001: d_up = d_result*(gate*sigmoid); d_gate = d_result*up*
        // (sigmoid + gate*sigmoid*(1-sigmoid)), with unchanged binary32 association.
        let sigmoid_gate = stable_sigmoid(gate_projection_value);
        let silu_gate = gate_projection_value * sigmoid_gate;
        let silu_derivative =
            sigmoid_gate + gate_projection_value * sigmoid_gate * (1.0_f32 - sigmoid_gate);
        up_projection_gradient.push(store(result_gradient_value * silu_gate)?);
        gate_projection_gradient.push(store(
            result_gradient_value * up_projection_value * silu_derivative,
        )?);
        advance_logical_index(shape, &mut logical_indices);
    }
    Ok(SwiGluBackwardResult {
        up_projection_gradient: Tensor::new(up_projection_gradient, shape.clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        gate_projection_gradient: Tensor::new(gate_projection_gradient, shape.clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}
