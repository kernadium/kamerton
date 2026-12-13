//! Independent scalar reference for the CubeCL RMSNorm tests.

use super::super::{RmsNormResult, TensorShape};
use crate::graph_support::assert_bits;

#[derive(Clone, Copy)]
pub(super) struct RmsReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) dimensions: [u64; 2],
    pub(super) residual_stream: &'case [f32],
    pub(super) normalization_scale: &'case [f32],
    pub(super) rms_epsilon: f32,
    pub(super) result_gradient: &'case [f32],
}

pub(super) struct RmsReferenceResult {
    normalized: Vec<f32>,
    mean_square: Vec<f32>,
    inverse_root_mean_square: Vec<f32>,
    residual_stream_gradient: Vec<f32>,
    normalization_scale_gradient: Vec<f32>,
}

pub(super) fn scalar_reference(case: RmsReferenceCase<'_>) -> RmsReferenceResult {
    let forward = kamerton_device_support::test_support::rms_norm_forward(
        case.residual_stream,
        case.normalization_scale,
        case.rms_epsilon,
        core::convert::identity,
    );
    let (residual_stream_gradient, normalization_scale_gradient) =
        kamerton_device_support::test_support::rms_norm_backward(
            case.residual_stream,
            case.normalization_scale,
            &forward.inverse_rms,
            case.result_gradient,
            kamerton_device_support::test_support::ReductionIdentity::PositiveZero,
            core::convert::identity,
            |grad, residual, inv| (grad * residual) * inv,
        );
    RmsReferenceResult {
        normalized: forward.output,
        mean_square: forward.mean_square,
        inverse_root_mean_square: forward.inverse_rms,
        residual_stream_gradient,
        normalization_scale_gradient,
    }
}

#[test]
fn should_preserve_positive_zero_projection_fold_bits_when_rms_norm_reference_runs_on_negative_zero()
 {
    // Given: a 1x1 RMSNorm case with unit residual/scale and a negative-zero output gradient.
    let case = RmsReferenceCase {
        case_id: "signed-zero-control",
        dimensions: [1, 1],
        residual_stream: &[1.0_f32],
        normalization_scale: &[1.0_f32],
        rms_epsilon: 0.0,
        result_gradient: &[-0.0_f32],
    };

    // When: CubeCL's RMSNorm scalar reference folds the projection from explicit +0.0.
    let observed = scalar_reference(case);

    // Then: (-0.0) - (+0.0) yields literal -0.0 (0x8000_0000) and scale gradient yields +0.0.
    assert_eq!(
        observed.residual_stream_gradient[0].to_bits(),
        0x8000_0000_u32
    );
    assert_eq!(
        observed.normalization_scale_gradient[0].to_bits(),
        0x0000_0000_u32
    );
}

pub(super) fn assert_reference(
    case: RmsReferenceCase<'_>,
    shape: &TensorShape,
    observed: &RmsNormResult,
    expected: &RmsReferenceResult,
) {
    assert_bits(
        case.case_id,
        "normalized",
        observed.normalized(),
        &expected.normalized,
    );
    assert_bits(
        case.case_id,
        "mean_square",
        observed.mean_square(),
        &expected.mean_square,
    );
    assert_bits(
        case.case_id,
        "inverse_root_mean_square",
        observed.inverse_root_mean_square(),
        &expected.inverse_root_mean_square,
    );
    assert_bits(
        case.case_id,
        "residual_stream_gradient",
        observed.residual_stream_gradient(),
        &expected.residual_stream_gradient,
    );
    assert_bits(
        case.case_id,
        "normalization_scale_gradient",
        observed.normalization_scale_gradient(),
        &expected.normalization_scale_gradient,
    );
    assert!(!core::ptr::eq(observed.shape(), shape));
    assert_ne!(
        observed.normalized().as_ptr(),
        case.residual_stream.as_ptr()
    );
    assert_ne!(
        observed.residual_stream_gradient().as_ptr(),
        case.result_gradient.as_ptr()
    );
    assert_ne!(
        observed.normalization_scale_gradient().as_ptr(),
        case.normalization_scale.as_ptr()
    );
}
