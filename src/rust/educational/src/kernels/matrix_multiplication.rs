//! Scalar GRAPH-001 matrix multiplication over arbitrary admitted tensor views.

pub(super) mod matrix_backward;
#[cfg(test)]
mod when_contiguous_lines_are_multiplied_tests;
#[cfg(test)]
pub(super) mod when_matrix_multiplication_is_evaluated_tests;

use crate::data_type::{Tensor, TensorElement, TensorView, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::tensor_mechanics::{contiguous_line, load, load_at, store};
use super::{EducationalExecutionProfile, KernelStorage, OperatorError};

/// The direct stride-aware route performs no hidden tensor materialization.
pub const DIRECT_EXECUTION: &str = "direct_execution";

/// One complete fresh matrix result and its input-route observations.
#[derive(Clone, Debug)]
pub struct MatrixMultiplicationResult<Element: TensorElement> {
    result: Tensor<Element>,
    left_view_class: TensorViewClass,
    right_view_class: TensorViewClass,
}

impl<Element: TensorElement> MatrixMultiplicationResult<Element> {
    pub(crate) const fn restore(result: Tensor<Element>) -> Self {
        Self {
            result,
            left_view_class: TensorViewClass::ContiguousZeroOffsetRowMajor,
            right_view_class: TensorViewClass::TransposedOrPermutedZeroOffset,
        }
    }

    pub(crate) fn into_result(self) -> Tensor<Element> {
        self.result
    }

    /// Returns the fresh canonical row-major result tensor.
    #[must_use]
    pub const fn result(&self) -> &Tensor<Element> {
        &self.result
    }

    /// Returns the admitted left-input view class.
    #[must_use]
    pub const fn left_view_class(&self) -> TensorViewClass {
        self.left_view_class
    }

    /// Returns the admitted right-input view class.
    #[must_use]
    pub const fn right_view_class(&self) -> TensorViewClass {
        self.right_view_class
    }

    /// Returns the fixed no-materialization execution disposition.
    #[must_use]
    pub const fn execution_disposition(&self) -> &'static str {
        DIRECT_EXECUTION
    }

    /// Returns the number of materialization records emitted by this direct route.
    #[must_use]
    pub const fn materialization_record_count(&self) -> usize {
        0
    }
}

/// Computes `result[row,column]` as the ascending shared-index binary32 sum of products.
///
/// Both operands retain their declared fp32 or bfloat16 storage through a sealed monomorphic
/// route. Values widen to binary32, every dot product accumulates in binary32 without a hidden
/// per-add store, and each result rounds once into the selected storage representation.
///
/// # Errors
///
/// Returns [`OperatorError`] before publishing a result if resolved profile, rank, dimensions,
/// tensor addressing, allocation, or finite validation fails.
pub fn matrix_multiplication<Element: KernelStorage>(
    left: &TensorView<'_, Element>,
    right: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<MatrixMultiplicationResult<Element>, OperatorError> {
    if Element::EXECUTION_PROFILE != execution_profile {
        return Err(OperatorError::UnsupportedViewOrDType);
    }
    let [output_rows, shared_dimension] = left.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    let [right_shared_dimension, output_columns] = right.shape().dimensions() else {
        return Err(OperatorError::RankMismatch);
    };
    if shared_dimension != right_shared_dimension {
        return Err(OperatorError::SharedDimensionMismatch);
    }

    let (result_shape, result_count) = checked_result_storage(*output_rows, *output_columns)?;
    let mut result_values = Vec::new();
    result_values
        .try_reserve_exact(result_count)
        .map_err(|_| OperatorError::ExtentOverflow)?;
    for output_row in 0..*output_rows {
        for output_column in 0..*output_columns {
            result_values.push(store(dot_product(
                left,
                right,
                output_row,
                output_column,
                *shared_dimension,
            )?)?);
        }
    }

    Ok(MatrixMultiplicationResult {
        result: Tensor::new(result_values, result_shape)
            .map_err(|_| OperatorError::ExtentOverflow)?,
        left_view_class: left.view_class(),
        right_view_class: right.view_class(),
    })
}

/// Checks result-shape arithmetic and the host index width before any allocation occurs.
pub(super) fn checked_result_storage(
    output_rows: u64,
    output_columns: u64,
) -> Result<(TensorShape, usize), OperatorError> {
    let result_shape = TensorShape::new(&[output_rows, output_columns])
        .map_err(|_| OperatorError::ExtentOverflow)?;
    let result_count =
        usize::try_from(result_shape.element_count()).map_err(|_| OperatorError::ExtentOverflow)?;
    Ok((result_shape, result_count))
}

/// Evaluates `left[output_row, k] * right[k, output_column]`, summed over ascending `k` from +0.
///
/// When both operands store their shared-axis line next to each other, as the forward's input row
/// and its transposed weight row do, both lines are borrowed once and read in order. Every other
/// layout addresses each element through its strides. Both routes load, multiply and add the
/// same values in the same order, so they give the same bits; the slice route only skips the
/// per-element coordinate arithmetic.
pub(super) fn dot_product<Element: KernelStorage>(
    left: &TensorView<'_, Element>,
    right: &TensorView<'_, Element>,
    output_row: u64,
    output_column: u64,
    shared_dimension: u64,
) -> Result<f32, OperatorError> {
    if let (Some(left_row), Some(right_column)) = (
        contiguous_line(left, 1, output_row)?,
        contiguous_line(right, 0, output_column)?,
    ) && u64::try_from(left_row.len()) == Ok(shared_dimension)
        && right_column.len() == left_row.len()
    {
        return contiguous_dot_product(left_row, right_column);
    }
    // NUMERICS-001: the scalar route fixes ascending shared-index accumulation and uses
    // ordinary IEEE multiply then add; no global fast-math or explicit fused operation exists.
    let mut sum = 0.0_f32;
    for shared_index in 0..shared_dimension {
        let left_value = load_at(left, &[output_row, shared_index])?;
        let right_value = load_at(right, &[shared_index, output_column])?;
        let product = left_value * right_value;
        sum += product;
    }
    Ok(sum)
}

/// The same ascending sum over two borrowed lines of equal length.
fn contiguous_dot_product<Element: KernelStorage>(
    left_row: &[Element],
    right_column: &[Element],
) -> Result<f32, OperatorError> {
    let mut sum = 0.0_f32;
    for (left_element, right_element) in left_row.iter().zip(right_column) {
        let left_value = load(*left_element)?;
        let right_value = load(*right_element)?;
        let product = left_value * right_value;
        sum += product;
    }
    Ok(sum)
}
