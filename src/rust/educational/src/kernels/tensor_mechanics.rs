//! Checked allocation, indexing, and logical-view mechanics shared by scalar kernels.

use crate::data_type::{DataTypeError, TensorView, TensorViewError};
use kamerton_contracts::v1::TensorShape;

use super::{EducationalExecutionProfile, KernelStorage, OperatorError};

pub(super) fn require_profile<Element: KernelStorage>(
    execution_profile: EducationalExecutionProfile,
) -> Result<(), OperatorError> {
    if Element::EXECUTION_PROFILE == execution_profile {
        Ok(())
    } else {
        Err(OperatorError::UnsupportedViewOrDType)
    }
}

pub(super) fn require_rank<Element: KernelStorage>(
    tensor: &TensorView<'_, Element>,
    expected_rank: usize,
) -> Result<(), OperatorError> {
    if tensor.shape().rank() == expected_rank {
        Ok(())
    } else {
        Err(OperatorError::RankMismatch)
    }
}

pub(super) fn require_same_shape<Element: KernelStorage>(
    left: &TensorView<'_, Element>,
    right: &TensorView<'_, Element>,
    mismatch: OperatorError,
) -> Result<(), OperatorError> {
    if left.shape() == right.shape() {
        Ok(())
    } else {
        Err(mismatch)
    }
}

pub(super) fn reserve_result<Element>(shape: &TensorShape) -> Result<Vec<Element>, OperatorError> {
    let element_count = native_element_count(shape)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(element_count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    Ok(result)
}

pub(super) fn zeroed_binary32_result(shape: &TensorShape) -> Result<Vec<f32>, OperatorError> {
    let element_count = native_element_count(shape)?;
    let mut result = Vec::new();
    result
        .try_reserve_exact(element_count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    result.resize(element_count, 0.0_f32);
    Ok(result)
}

pub(super) fn native_element_count(shape: &TensorShape) -> Result<usize, OperatorError> {
    usize::try_from(shape.element_count()).map_err(|_| OperatorError::ExtentOverflow)
}

pub(super) fn load_at<Element: KernelStorage>(
    tensor: &TensorView<'_, Element>,
    logical_indices: &[u64],
) -> Result<f32, OperatorError> {
    load(*tensor.value_at(logical_indices).map_err(map_view_error)?)
}

/// Widens one stored element to binary32, refusing a nonfinite value.
pub(super) fn load<Element: KernelStorage>(element: Element) -> Result<f32, OperatorError> {
    element.load().map_err(map_data_type_error)
}

/// Borrows one line of a rank-two view as a storage slice when its elements are adjacent.
pub(super) fn contiguous_line<'storage, Element: KernelStorage>(
    tensor: &TensorView<'storage, Element>,
    axis: usize,
    fixed: u64,
) -> Result<Option<&'storage [Element]>, OperatorError> {
    tensor.contiguous_line(axis, fixed).map_err(map_view_error)
}

pub(super) fn load_unsigned32_at(
    tensor: &TensorView<'_, u32>,
    logical_indices: &[u64],
) -> Result<u32, OperatorError> {
    tensor
        .value_at(logical_indices)
        .copied()
        .map_err(map_view_error)
}

pub(super) fn store<Element: KernelStorage>(value: f32) -> Result<Element, OperatorError> {
    Element::store(value).map_err(map_data_type_error)
}

pub(super) fn advance_logical_index(shape: &TensorShape, logical_indices: &mut [u64]) {
    for logical_axis in (0..logical_indices.len()).rev() {
        logical_indices[logical_axis] += 1;
        if logical_indices[logical_axis] < shape.dimensions()[logical_axis] {
            return;
        }
        logical_indices[logical_axis] = 0;
    }
}

pub(super) fn index_2d(
    output_row: u64,
    output_column: u64,
    output_columns: u64,
) -> Result<usize, OperatorError> {
    let linear_index = output_row
        .checked_mul(output_columns)
        .and_then(|row_base| row_base.checked_add(output_column))
        .ok_or(OperatorError::ExtentOverflow)?;
    usize::try_from(linear_index).map_err(|_| OperatorError::ExtentOverflow)
}

fn map_data_type_error(error: DataTypeError) -> OperatorError {
    match error {
        DataTypeError::NonFiniteValue { .. } => OperatorError::NonFiniteValue,
    }
}

fn map_view_error(error: TensorViewError) -> OperatorError {
    match error {
        TensorViewError::ExtentOverflow | TensorViewError::AllocationFailed => {
            OperatorError::ExtentOverflow
        }
        TensorViewError::RankMismatch
        | TensorViewError::ZeroStride
        | TensorViewError::ZeroTransformStep
        | TensorViewError::InvalidPermutation
        | TensorViewError::AxisOrderMismatch
        | TensorViewError::OutOfBounds
        | TensorViewError::OverlappingElements
        | TensorViewError::StorageLengthMismatch => OperatorError::UnsupportedViewOrDType,
    }
}
