//! GRAPH-001 residual forward addition.

use crate::data_type::{Tensor, TensorView};

use super::super::tensor_mechanics::{
    advance_logical_index, load_at, native_element_count, require_profile, require_rank,
    require_same_shape, reserve_result, store,
};
use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// Adds a block delta to the residual stream and stores one fresh compute-mode result.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if rank, dimensions, resolved storage,
/// finite-value validation, result extent, or store validation fails.
pub fn residual_forward<Element: KernelStorage>(
    residual_stream: &TensorView<'_, Element>,
    down_projection: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    require_rank(residual_stream, 2)?;
    require_rank(down_projection, 2)?;
    require_same_shape(
        residual_stream,
        down_projection,
        OperatorError::DimensionMismatch,
    )?;
    require_profile::<Element>(execution_profile)?;
    let shape = residual_stream.shape();
    let element_count = native_element_count(shape)?;
    let mut next_residual_stream = reserve_result(shape)?;
    let mut logical_indices = [0_u64; 2];
    for _ in 0..element_count {
        let residual_stream_value = load_at(residual_stream, &logical_indices)?;
        let down_projection_value = load_at(down_projection, &logical_indices)?;
        next_residual_stream.push(store(residual_stream_value + down_projection_value)?);
        advance_logical_index(shape, &mut logical_indices);
    }
    Tensor::new(next_residual_stream, shape.clone()).map_err(|_| OperatorError::ExtentOverflow)
}
