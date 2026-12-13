//! Raw selected-buffer extent/dtype authentication and fresh runtime allocation.

use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use kamerton_contracts::v1::{ElementDataType, TensorShape};

use crate::optimizer::OptimizerStepError;

pub(super) fn require_tensor(
    tensor: &TensorHandle,
    shape: &TensorShape,
    data_type: ElementDataType,
) -> Result<(), OptimizerStepError> {
    let expected_type =
        super::state_element_type(data_type).ok_or(OptimizerStepError::InventoryMismatch)?;
    let valid_shape = tensor.shape().len() == shape.rank()
        && tensor
            .shape()
            .iter()
            .zip(shape.dimensions())
            .all(|(actual, expected)| u64::try_from(*actual) == Ok(*expected));
    if tensor.dtype == expected_type && valid_shape {
        Ok(())
    } else {
        Err(OptimizerStepError::InventoryMismatch)
    }
}

pub(super) fn empty_tensor(
    client: &Client,
    shape: &TensorShape,
    data_type: ElementDataType,
) -> Result<TensorHandle, OptimizerStepError> {
    let dimensions = dimensions(shape)?;
    let element_count = usize::try_from(shape.element_count())
        .map_err(|_| OptimizerStepError::ExtentUnrepresentable)?;
    let element_type =
        super::state_element_type(data_type).ok_or(OptimizerStepError::InventoryMismatch)?;
    let byte_count = element_count
        .checked_mul(element_type.size())
        .ok_or(OptimizerStepError::ExtentUnrepresentable)?;
    Ok(TensorHandle::new_contiguous(
        dimensions,
        client.empty(byte_count),
        element_type,
    ))
}

fn dimensions(shape: &TensorShape) -> Result<Vec<usize>, OptimizerStepError> {
    let mut dimensions = Vec::new();
    dimensions
        .try_reserve_exact(shape.rank())
        .map_err(|_| OptimizerStepError::AllocationFailed)?;
    for dimension in shape.dimensions() {
        dimensions.push(
            usize::try_from(*dimension).map_err(|_| OptimizerStepError::ExtentUnrepresentable)?,
        );
    }
    Ok(dimensions)
}
