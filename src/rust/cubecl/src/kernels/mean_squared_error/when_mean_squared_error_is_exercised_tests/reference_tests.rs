//! Independent scalar reference for the CubeCL mean-squared-error tests.

use super::super::{MeanSquaredErrorBackwardResult, MeanSquaredErrorForwardResult, TensorShape};
use crate::graph_support::assert_bits;

#[derive(Clone, Copy)]
pub(super) struct MeanSquaredErrorReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) dimensions: &'case [u64],
    pub(super) prediction: &'case [f32],
    pub(super) target: &'case [f32],
    pub(super) loss_gradient: f32,
}

pub(super) struct MeanSquaredErrorReferenceResult {
    loss: f32,
    prediction_gradient: Vec<f32>,
}

pub(super) fn scalar_reference(
    case: MeanSquaredErrorReferenceCase<'_>,
) -> MeanSquaredErrorReferenceResult {
    let mut squared_error_sum = 0.0_f32;
    let mut prediction_gradient = Vec::with_capacity(case.prediction.len());
    let denominator = case.prediction.len() as f32;
    for (prediction, target) in case.prediction.iter().zip(case.target) {
        let difference = prediction - target;
        let squared_difference = difference * difference;
        squared_error_sum += squared_difference;
        let local_gradient = (2.0_f32 * difference) / denominator;
        prediction_gradient.push(local_gradient * case.loss_gradient);
    }
    MeanSquaredErrorReferenceResult {
        loss: squared_error_sum / denominator,
        prediction_gradient,
    }
}

pub(super) fn assert_reference(
    case: MeanSquaredErrorReferenceCase<'_>,
    shape: &TensorShape,
    forward: &MeanSquaredErrorForwardResult,
    backward: &MeanSquaredErrorBackwardResult,
    expected: &MeanSquaredErrorReferenceResult,
) {
    assert_eq!(
        forward.loss().to_bits(),
        expected.loss.to_bits(),
        "{}:loss",
        case.case_id
    );
    assert_bits(
        case.case_id,
        "prediction_gradient",
        backward.prediction_gradient(),
        &expected.prediction_gradient,
    );
    assert_eq!(forward.input_shape(), shape);
    assert_eq!(backward.shape(), shape);
    assert!(!core::ptr::eq(forward.input_shape(), shape));
    assert!(!core::ptr::eq(backward.shape(), shape));
    assert_ne!(
        backward.prediction_gradient().as_ptr(),
        case.prediction.as_ptr()
    );
    assert_ne!(
        backward.prediction_gradient().as_ptr(),
        case.target.as_ptr()
    );
}
