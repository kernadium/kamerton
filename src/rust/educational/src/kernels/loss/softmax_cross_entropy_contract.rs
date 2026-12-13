//! Shared GRAPH-001 shape and class-index admission for cross-entropy operators.

use crate::data_type::TensorView;

use super::super::tensor_mechanics::{load_unsigned32_at, require_rank};
use super::super::{KernelStorage, OperatorError};

pub(in crate::kernels) fn require_softmax_inputs<Element: KernelStorage>(
    scores: &TensorView<'_, Element>,
    class_index: &TensorView<'_, u32>,
) -> Result<[u64; 2], OperatorError> {
    require_rank(scores, 2)?;
    if class_index.shape().rank() != 1 {
        return Err(OperatorError::RankMismatch);
    }
    let [batch_size, output_width] = scores.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [class_index_batch_size] = class_index.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if batch_size != class_index_batch_size {
        return Err(OperatorError::DimensionMismatch);
    }
    Ok([*batch_size, *output_width])
}

pub(in crate::kernels) fn validate_class_indices(
    class_index: &TensorView<'_, u32>,
    output_width: u64,
) -> Result<Vec<u32>, OperatorError> {
    let batch_size = class_index.shape().dimensions()[0];
    let native_batch_size =
        usize::try_from(batch_size).map_err(|_| OperatorError::ExtentOverflow)?;
    let mut validated = Vec::new();
    validated
        .try_reserve_exact(native_batch_size)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let mut class_index_position = [0_u64; 1];
    for batch_index in 0..batch_size {
        class_index_position[0] = batch_index;
        let selected_class = load_unsigned32_at(class_index, &class_index_position)?;
        if u64::from(selected_class) >= output_width {
            return Err(OperatorError::ClassIndexOutOfRange);
        }
        validated.push(selected_class);
    }
    Ok(validated)
}
