//! Independent scalar reference for CubeCL dense-backward tests.

use super::super::{DenseBackwardResult, DenseProjectionShape};
use crate::graph_support::assert_bits;

#[derive(Clone, Copy)]
pub(super) struct DenseBackwardReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) batch_size: u64,
    pub(super) input_width: u64,
    pub(super) output_width: u64,
    pub(super) input: &'case [f32],
    pub(super) weight: &'case [f32],
    pub(super) result_gradient: &'case [f32],
}

pub(super) struct DenseBackwardReferenceResult {
    input_gradient: Vec<f32>,
    weight_gradient: Vec<f32>,
    bias_gradient: Vec<f32>,
}

pub(super) fn scalar_reference(
    case: DenseBackwardReferenceCase<'_>,
) -> DenseBackwardReferenceResult {
    let shape = kamerton_device_support::test_support::DenseShape {
        rows: case.batch_size as usize,
        input_width: case.input_width as usize,
        output_width: case.output_width as usize,
    };
    let input_gradient = kamerton_device_support::test_support::dense_input_gradient(
        case.result_gradient,
        case.weight,
        shape,
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
        core::convert::identity,
    );
    let (weight_gradient, _) = kamerton_device_support::test_support::dense_weight_gradient(
        case.input,
        case.result_gradient,
        shape,
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
    );
    let bias_gradient = kamerton_device_support::test_support::dense_bias_gradient(
        case.result_gradient,
        shape.rows,
        shape.output_width,
        kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
    );
    DenseBackwardReferenceResult {
        input_gradient,
        weight_gradient,
        bias_gradient,
    }
}

#[test]
fn should_canonicalize_single_negative_zero_term_to_positive_zero_when_dense_backward_reference_runs()
 {
    // Given: a single-element dense backward case whose gradient term is IEEE-754 negative zero.
    let case = DenseBackwardReferenceCase {
        case_id: "signed-zero-control",
        batch_size: 1,
        input_width: 1,
        output_width: 1,
        input: &[1.0_f32],
        weight: &[1.0_f32],
        result_gradient: &[-0.0_f32],
    };

    // When: CubeCL's dense-backward scalar reference accumulates from explicit +0.0.
    let observed = scalar_reference(case);

    // Then: input, weight, and bias gradients all carry the literal +0.0 bit pattern 0x0000_0000.
    assert_eq!(observed.input_gradient[0].to_bits(), 0x0000_0000_u32);
    assert_eq!(observed.weight_gradient[0].to_bits(), 0x0000_0000_u32);
    assert_eq!(observed.bias_gradient[0].to_bits(), 0x0000_0000_u32);
}

pub(super) fn assert_reference(
    case: DenseBackwardReferenceCase<'_>,
    shape: &DenseProjectionShape,
    observed: &DenseBackwardResult,
    expected: &DenseBackwardReferenceResult,
) {
    assert_eq!(observed.shape(), shape, "{}:shape", case.case_id);
    assert!(!core::ptr::eq(observed.shape(), shape));
    assert_bits(
        case.case_id,
        "input_gradient",
        observed.input_gradient(),
        &expected.input_gradient,
    );
    assert_bits(
        case.case_id,
        "weight_gradient",
        observed.weight_gradient(),
        &expected.weight_gradient,
    );
    assert_bits(
        case.case_id,
        "bias_gradient",
        observed.bias_gradient(),
        &expected.bias_gradient,
    );
    assert_ne!(observed.input_gradient().as_ptr(), case.input.as_ptr());
    assert_ne!(observed.weight_gradient().as_ptr(), case.weight.as_ptr());
    assert_ne!(
        observed.bias_gradient().as_ptr(),
        case.result_gradient.as_ptr()
    );
    assert_ne!(
        observed.input_gradient().as_ptr(),
        observed.weight_gradient().as_ptr()
    );
    assert_ne!(
        observed.input_gradient().as_ptr(),
        observed.bias_gradient().as_ptr()
    );
    assert_ne!(
        observed.weight_gradient().as_ptr(),
        observed.bias_gradient().as_ptr()
    );
}
