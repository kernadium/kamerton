//! Independent scalar reference for the CubeCL residual tests.

use super::super::{ResidualBackwardResult, ResidualForwardResult, TensorShape};
use crate::graph_support::assert_bits;

#[derive(Clone, Copy)]
pub(super) struct ResidualReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) dimensions: [u64; 2],
    pub(super) residual_stream: &'case [f32],
    pub(super) down_projection: &'case [f32],
    pub(super) result_gradient: &'case [f32],
}

pub(super) fn assert_reference(
    case: ResidualReferenceCase<'_>,
    shape: &TensorShape,
    forward: &ResidualForwardResult,
    backward: &ResidualBackwardResult,
) {
    let expected_forward = kamerton_device_support::test_support::residual_add(
        case.residual_stream,
        case.down_projection,
        core::convert::identity,
    );
    assert_bits(
        case.case_id,
        "next_residual_stream",
        forward.next_residual_stream(),
        &expected_forward,
    );
    assert_bits(
        case.case_id,
        "residual_stream_gradient",
        backward.residual_stream_gradient(),
        case.result_gradient,
    );
    assert_bits(
        case.case_id,
        "down_projection_gradient",
        backward.down_projection_gradient(),
        case.result_gradient,
    );
    assert!(!core::ptr::eq(forward.shape(), shape));
    assert!(!core::ptr::eq(backward.shape(), shape));
    assert_ne!(
        forward.next_residual_stream().as_ptr(),
        case.residual_stream.as_ptr()
    );
    assert_ne!(
        forward.next_residual_stream().as_ptr(),
        case.down_projection.as_ptr()
    );
    assert_ne!(
        backward.residual_stream_gradient().as_ptr(),
        case.result_gradient.as_ptr()
    );
    assert_ne!(
        backward.down_projection_gradient().as_ptr(),
        case.result_gradient.as_ptr()
    );
    assert_ne!(
        backward.residual_stream_gradient().as_ptr(),
        backward.down_projection_gradient().as_ptr()
    );
}
