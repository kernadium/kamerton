//! GRAPH-001 residual reverse copy semantics.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_rank,
    reserve_result, store,
};
use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// Two fresh nonaliasing gradients produced by residual reverse evaluation.
#[derive(Clone, Debug)]
pub struct ResidualBackwardResult<Element: KernelStorage> {
    residual_stream_gradient: Tensor<Element>,
    down_projection_gradient: Tensor<Element>,
}

impl<Element: KernelStorage> ResidualBackwardResult<Element> {
    /// Returns the fresh gradient for the residual identity edge.
    #[must_use]
    pub const fn residual_stream_gradient(&self) -> &Tensor<Element> {
        &self.residual_stream_gradient
    }

    /// Returns the fresh gradient for the block down-projection edge.
    #[must_use]
    pub const fn down_projection_gradient(&self) -> &Tensor<Element> {
        &self.down_projection_gradient
    }

    pub(crate) fn into_parts(self) -> (Tensor<Element>, Tensor<Element>) {
        (self.residual_stream_gradient, self.down_projection_gradient)
    }
}

/// Produces two fresh compute-mode copies of the next residual-stream gradient.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing either result if rank, resolved storage,
/// finite-value validation, result extent, or store validation fails.
pub fn residual_backward<Element: KernelStorage>(
    result_gradient: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<ResidualBackwardResult<Element>, OperatorError> {
    require_rank(result_gradient, 2)?;
    require_profile::<Element>(execution_profile)?;
    let shape = result_gradient.shape();
    let element_count = native_element_count(shape)?;
    let mut residual_stream_gradient = reserve_result(shape)?;
    let mut down_projection_gradient = reserve_result(shape)?;
    let mut logical_indices = [0_u64; 2];
    for _ in 0..element_count {
        let result_gradient_value = load_at(result_gradient, &logical_indices)?;
        residual_stream_gradient.push(store(result_gradient_value)?);
        down_projection_gradient.push(store(result_gradient_value)?);
        advance_logical_index(shape, &mut logical_indices);
    }
    Ok(ResidualBackwardResult {
        residual_stream_gradient: Tensor::new(residual_stream_gradient, shape.clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
        down_projection_gradient: Tensor::new(down_projection_gradient, shape.clone())
            .map_err(|_| OperatorError::ExtentOverflow)?,
    })
}
