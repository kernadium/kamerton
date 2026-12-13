//! Checked shapes used by the descending reverse's existing primitive calls.

use super::CubeClGraphBackwardError;
use kamerton_contracts::v1::{DenseProjectionShape, TensorShape};

pub(super) fn dense_shape(
    batch_size: i32,
    input_width: i32,
    output_width: i32,
) -> Result<DenseProjectionShape, CubeClGraphBackwardError> {
    Ok(DenseProjectionShape::new(
        dimension(batch_size)?,
        dimension(input_width)?,
        dimension(output_width)?,
    )?)
}

pub(super) fn vector_shape(width: i32) -> Result<TensorShape, CubeClGraphBackwardError> {
    TensorShape::new(&[dimension(width)?])
        .map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)
}

fn dimension(value: i32) -> Result<u64, CubeClGraphBackwardError> {
    u64::try_from(value).map_err(|_| CubeClGraphBackwardError::RetainedStateMismatch)
}
