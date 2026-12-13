//! Independent scalar reference for CubeCL matrix-multiplication tests.

use super::super::{MatrixMultiplicationResult, TensorShape};

#[derive(Clone, Copy)]
pub(super) struct MatrixReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) left_dimensions: [u64; 2],
    pub(super) right_dimensions: [u64; 2],
    pub(super) left: &'case [f32],
    pub(super) right: &'case [f32],
}

pub(super) struct MatrixReferenceResult {
    dimensions: [u64; 2],
    values: Vec<f32>,
}

pub(super) fn scalar_reference(case: MatrixReferenceCase<'_>) -> MatrixReferenceResult {
    let [output_rows, shared_dimension] = case.left_dimensions.map(|value| value as usize);
    let output_columns = case.right_dimensions[1] as usize;
    MatrixReferenceResult {
        dimensions: [output_rows as u64, output_columns as u64],
        values: kamerton_device_support::test_support::matrix_multiply(
            case.left,
            case.right,
            output_rows,
            shared_dimension,
            output_columns,
        ),
    }
}

pub(super) fn assert_reference(
    case: MatrixReferenceCase<'_>,
    left_shape: &TensorShape,
    right_shape: &TensorShape,
    observed: &MatrixMultiplicationResult,
    expected: &MatrixReferenceResult,
) {
    assert_eq!(observed.shape().dimensions(), expected.dimensions);
    crate::graph_support::assert_bits(case.case_id, "values", observed.values(), &expected.values);
    assert!(!core::ptr::eq(observed.shape(), left_shape));
    assert!(!core::ptr::eq(observed.shape(), right_shape));
    assert_ne!(observed.values().as_ptr(), case.left.as_ptr());
    assert_ne!(observed.values().as_ptr(), case.right.as_ptr());
}
