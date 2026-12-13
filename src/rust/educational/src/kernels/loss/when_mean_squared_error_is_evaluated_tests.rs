//! Behavior tests for all-element mean-squared-error forward and reverse evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{ElementDataType, Tensor, TensorView};
use crate::engine::ActivationCache;

use super::super::kernel_test_support::{
    ViewFixtureKind, assert_fresh_outputs, bfloat16, binary32, invocation, rank_two_view_fixture,
    retained_bfloat16_bits,
};
use super::super::{
    EducationalExecutionProfile, KernelStorage, OperatorError, mean_squared_error_backward,
    mean_squared_error_forward,
};

const BATCH_IDENTITY: &str = "batch-0001";
const INVOCATION_IDENTITY: &str = "loss.mean_squared_error";
const BINARY32_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::Binary32Diagnostic;
const BFLOAT16_PROFILE: EducationalExecutionProfile =
    EducationalExecutionProfile::BFloat16Conformance;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MeanSquaredErrorTensorRole {
    Prediction,
    Target,
}

fn evaluate_forward<Element: KernelStorage>(
    activation_cache: &mut ActivationCache,
    generation_id: &str,
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<f32>, OperatorError> {
    mean_squared_error_forward(
        prediction,
        target,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        execution_profile,
    )
}

fn evaluate_backward<Element: KernelStorage>(
    activation_cache: &mut ActivationCache,
    generation_id: &str,
    prediction: &TensorView<'_, Element>,
    target: &TensorView<'_, Element>,
    loss_gradient: &TensorView<'_, f32>,
    execution_profile: EducationalExecutionProfile,
) -> Result<Tensor<Element>, OperatorError> {
    mean_squared_error_backward(
        prediction,
        target,
        loss_gradient,
        invocation(
            activation_cache,
            generation_id,
            BATCH_IDENTITY,
            INVOCATION_IDENTITY,
        ),
        execution_profile,
    )
}

#[rstest]
#[case::prediction_contiguous(MeanSquaredErrorTensorRole::Prediction, ViewFixtureKind::Contiguous)]
#[case::prediction_transposed(MeanSquaredErrorTensorRole::Prediction, ViewFixtureKind::Transposed)]
#[case::prediction_offset(MeanSquaredErrorTensorRole::Prediction, ViewFixtureKind::Offset)]
#[case::prediction_strided(MeanSquaredErrorTensorRole::Prediction, ViewFixtureKind::Strided)]
#[case::target_contiguous(MeanSquaredErrorTensorRole::Target, ViewFixtureKind::Contiguous)]
#[case::target_transposed(MeanSquaredErrorTensorRole::Target, ViewFixtureKind::Transposed)]
#[case::target_offset(MeanSquaredErrorTensorRole::Target, ViewFixtureKind::Offset)]
#[case::target_strided(MeanSquaredErrorTensorRole::Target, ViewFixtureKind::Strided)]
fn should_preserve_results_when_each_view_class_occupies_each_tensor_role(
    #[case] targeted_role: MeanSquaredErrorTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one loss input uses the targeted admitted view while its peer stays contiguous.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let prediction_fixture = rank_two_view_fixture(
        &[1.0, 3.0, -1.0, 1.0],
        [2, 2],
        selected(MeanSquaredErrorTensorRole::Prediction),
    )?;
    let target_fixture = rank_two_view_fixture(
        &[0.0, 1.0, 1.0, 1.0],
        [2, 2],
        selected(MeanSquaredErrorTensorRole::Target),
    )?;
    let prediction = prediction_fixture.view()?;
    let target = target_fixture.view()?;
    let loss_gradient = binary32(&[1.0], &[])?;
    let loss_gradient_view = loss_gradient.view()?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: forward and matching backward traverse both logical views.
    let loss = evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction,
        &target,
        BINARY32_PROFILE,
    )?;
    let prediction_gradient = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction,
        &target,
        &loss_gradient_view,
        BINARY32_PROFILE,
    )?;

    // Then: the all-element mean and derivative are invariant and freshly allocated.
    assert_eq!(loss.shape().dimensions(), &[]);
    assert_eq!(loss.values(), &[2.25]);
    assert_eq!(prediction_gradient.values(), &[0.5, 1.0, -1.0, 0.0]);
    assert_fresh_outputs(
        &[&loss, &prediction_gradient],
        &[&prediction, &target, &loss_gradient_view],
    )?;
    let targeted_class = if targeted_role == MeanSquaredErrorTensorRole::Prediction {
        prediction.view_class()
    } else {
        target.view_class()
    };
    let expected_class = if targeted_role == MeanSquaredErrorTensorRole::Prediction {
        prediction_fixture.expected_class()
    } else {
        target_fixture.expected_class()
    };
    assert_eq!(targeted_class, expected_class);
    Ok(())
}

#[test]
fn should_apply_upstream_gradient_when_loss_gradient_is_nonunit() -> Result<(), Box<dyn Error>> {
    // Given: two prediction errors and an upstream scalar of one half.
    let prediction = binary32(&[1.0, 3.0], &[1, 2])?;
    let target = binary32(&[0.0, 1.0], &[1, 2])?;
    let loss_gradient = binary32(&[0.5], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        BINARY32_PROFILE,
    )?;

    // When: the matching backward operation applies the complete chain factor.
    let observed = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &loss_gradient.view()?,
        BINARY32_PROFILE,
    )?;

    // Then: two times error over two is multiplied by the upstream one half.
    assert_eq!(observed.values(), &[0.5, 1.0]);
    Ok(())
}

#[test]
fn should_use_fp32_loss_and_bfloat16_gradient_when_bfloat16_profile_is_evaluated()
-> Result<(), Box<dyn Error>> {
    // Given: exact bfloat16 operands and one fp32 upstream scalar.
    let prediction = bfloat16(&[1.0, 3.0], &[1, 2])?;
    let target = bfloat16(&[0.0, 1.0], &[1, 2])?;
    let loss_gradient = binary32(&[1.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: the bfloat16 route evaluates forward and backward.
    let loss = evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        BFLOAT16_PROFILE,
    )?;
    let prediction_gradient = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &loss_gradient.view()?,
        BFLOAT16_PROFILE,
    )?;

    // Then: the reduction stays fp32 while activation gradients round to bfloat16.
    assert_eq!(loss.element_data_type(), ElementDataType::Binary32);
    assert_eq!(loss.values(), &[2.5]);
    assert_eq!(
        prediction_gradient.element_data_type(),
        ElementDataType::BFloat16
    );
    assert_eq!(
        retained_bfloat16_bits(&prediction_gradient),
        [0x3F80, 0x4000]
    );
    Ok(())
}

#[test]
fn should_refuse_shape_mismatch_when_prediction_and_target_shapes_differ()
-> Result<(), Box<dyn Error>> {
    // Given: equal element counts arranged into different logical shapes.
    let prediction = binary32(&[1.0, 2.0], &[1, 2])?;
    let target = binary32(&[1.0, 2.0], &[2])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: forward validates complete shape equality before numerical evaluation.
    let observed = evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        BINARY32_PROFILE,
    );

    // Then: the ARCH-001 shape-mismatch identity is returned.
    assert_eq!(observed.err(), Some(OperatorError::ShapeMismatch));
    Ok(())
}

#[test]
fn should_preserve_forward_cache_when_loss_gradient_shape_is_invalid() -> Result<(), Box<dyn Error>>
{
    // Given: one retained forward pair and both invalid rank-one and valid scalar gradients.
    let prediction = binary32(&[1.0], &[1])?;
    let target = binary32(&[0.0], &[1])?;
    let invalid_loss_gradient = binary32(&[1.0], &[1])?;
    let valid_loss_gradient = binary32(&[1.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        BINARY32_PROFILE,
    )?;

    // When: backward receives the invalid rank-one upstream value.
    let invalid_result = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &invalid_loss_gradient.view()?,
        BINARY32_PROFILE,
    );

    // Then: shape refusal leaves the entry available to one valid scalar retry.
    assert_eq!(invalid_result.err(), Some(OperatorError::ShapeMismatch));
    let valid_result = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &valid_loss_gradient.view()?,
        BINARY32_PROFILE,
    )?;
    assert_eq!(valid_result.values(), &[2.0]);
    Ok(())
}

#[test]
fn should_preserve_non_finite_class_when_real_kernel_arithmetic_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: finite stored values whose actual subtraction overflows binary32.
    let prediction = binary32(&[f32::MAX], &[1])?;
    let target = binary32(&[-f32::MAX], &[1])?;
    // When: the real kernel guard detects the overflow and the engine maps that typed cause.
    let cause = super::mean_squared_error_forward::mean_squared_error_forward_raw(
        &prediction.view()?,
        &target.view()?,
        BINARY32_PROFILE,
    )
    .err()
    .ok_or("actual overflow was not detected")?;
    assert_eq!(cause, OperatorError::NonFiniteValue);
    let failure = kamerton_host_runner::operation_error::OperationFailure::from(
        crate::engine::GraphExecutionError::Operator(cause),
    );
    // Then: the real path keeps non_finite, not unknown repeatability or usage.
    assert!(matches!(
        failure.class,
        kamerton_host_runner::operation_error::OperationFailureClass::NonFinite
    ));
    Ok(())
}

#[test]
fn should_leave_cache_unchanged_when_forward_arithmetic_is_nonfinite() -> Result<(), Box<dyn Error>>
{
    // Given: one overflowing pair followed by a finite pair using the same invocation identity.
    let overflowing_prediction = binary32(&[f32::MAX], &[1])?;
    let overflowing_target = binary32(&[-f32::MAX], &[1])?;
    let finite_prediction = binary32(&[1.0], &[1])?;
    let finite_target = binary32(&[0.0], &[1])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();

    // When: forward evaluation encounters a nonfinite difference.
    let overflowing_result = evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &overflowing_prediction.view()?,
        &overflowing_target.view()?,
        BINARY32_PROFILE,
    );

    // Then: no cache record is committed, so the finite invocation can still succeed.
    assert_eq!(
        overflowing_result.err(),
        Some(OperatorError::NonFiniteValue)
    );
    let finite_result = evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &finite_prediction.view()?,
        &finite_target.view()?,
        BINARY32_PROFILE,
    )?;
    assert_eq!(finite_result.values(), &[1.0]);
    Ok(())
}

#[test]
fn should_authenticate_target_and_consume_once_when_backward_uses_forward_cache()
-> Result<(), Box<dyn Error>> {
    // Given: one retained pair, an equal-valued substitute target, and a scalar loss gradient.
    let prediction = binary32(&[1.0], &[1])?;
    let target = binary32(&[0.0], &[1])?;
    let substitute_target = binary32(&[0.0], &[1])?;
    let loss_gradient = binary32(&[1.0], &[])?;
    let mut activation_cache = ActivationCache::new_for_test(BATCH_IDENTITY)?;
    let generation_id = activation_cache.parameter_generation_id().to_owned();
    evaluate_forward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        BINARY32_PROFILE,
    )?;

    // When: backward first presents the wrong allocation, then the exact retained pair twice.
    let mismatched = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &substitute_target.view()?,
        &loss_gradient.view()?,
        BINARY32_PROFILE,
    );
    let matched = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &loss_gradient.view()?,
        BINARY32_PROFILE,
    )?;
    let repeated = evaluate_backward(
        &mut activation_cache,
        &generation_id,
        &prediction.view()?,
        &target.view()?,
        &loss_gradient.view()?,
        BINARY32_PROFILE,
    );

    // Then: mismatch does not consume, the exact pair succeeds, and reuse is refused.
    assert_eq!(mismatched.err(), Some(OperatorError::StaleOrMissingCache));
    assert_eq!(matched.values(), &[2.0]);
    assert_eq!(repeated.err(), Some(OperatorError::StaleOrMissingCache));
    Ok(())
}
