//! Behavior tests for gain-only RMSNorm forward and reverse evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{ElementDataType, NormalizedLayoutTransform, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::super::kernel_test_support::{
    Binary32ViewFixture, ViewFixtureKind, assert_fresh_outputs, bfloat16, bfloat16_bits, binary32,
    rank_one_view_fixture, rank_two_view_fixture, retained_bfloat16_bits,
};
use super::super::{EducationalExecutionProfile, OperatorError};
use super::rms_norm_backward::rms_norm_backward_raw as rms_norm_backward;
use super::rms_norm_forward::rms_norm_forward_raw as rms_norm_forward;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RmsNormTensorRole {
    ResidualStream,
    NormalizationScale,
    ResultGradient,
    InverseRootMeanSquare,
}

struct RmsNormViewFixtures {
    residual_stream: Binary32ViewFixture,
    normalization_scale: Binary32ViewFixture,
    result_gradient: Binary32ViewFixture,
    inverse_root_mean_square: Binary32ViewFixture,
}

#[rstest]
#[case::residual_stream_contiguous(RmsNormTensorRole::ResidualStream, ViewFixtureKind::Contiguous)]
#[case::residual_stream_transposed(RmsNormTensorRole::ResidualStream, ViewFixtureKind::Transposed)]
#[case::residual_stream_offset(RmsNormTensorRole::ResidualStream, ViewFixtureKind::Offset)]
#[case::residual_stream_strided(RmsNormTensorRole::ResidualStream, ViewFixtureKind::Strided)]
#[case::normalization_scale_contiguous(
    RmsNormTensorRole::NormalizationScale,
    ViewFixtureKind::Contiguous
)]
#[case::normalization_scale_offset(RmsNormTensorRole::NormalizationScale, ViewFixtureKind::Offset)]
#[case::normalization_scale_strided(
    RmsNormTensorRole::NormalizationScale,
    ViewFixtureKind::Strided
)]
#[case::result_gradient_contiguous(RmsNormTensorRole::ResultGradient, ViewFixtureKind::Contiguous)]
#[case::result_gradient_transposed(RmsNormTensorRole::ResultGradient, ViewFixtureKind::Transposed)]
#[case::result_gradient_offset(RmsNormTensorRole::ResultGradient, ViewFixtureKind::Offset)]
#[case::result_gradient_strided(RmsNormTensorRole::ResultGradient, ViewFixtureKind::Strided)]
#[case::inverse_root_mean_square_contiguous(
    RmsNormTensorRole::InverseRootMeanSquare,
    ViewFixtureKind::Contiguous
)]
#[case::inverse_root_mean_square_offset(
    RmsNormTensorRole::InverseRootMeanSquare,
    ViewFixtureKind::Offset
)]
#[case::inverse_root_mean_square_strided(
    RmsNormTensorRole::InverseRootMeanSquare,
    ViewFixtureKind::Strided
)]
fn should_preserve_rms_norm_results_when_each_realizable_view_class_occupies_each_tensor_role(
    #[case] targeted_role: RmsNormTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one targeted RMSNorm role uses one admitted class while peers remain canonical.
    let fixtures = rms_norm_view_fixtures(targeted_role, fixture_kind)?;
    let residual_stream = fixtures.residual_stream.view()?;
    let normalization_scale = fixtures.normalization_scale.view()?;
    let result_gradient = fixtures.result_gradient.view()?;
    let inverse_root_mean_square = fixtures.inverse_root_mean_square.view()?;

    // When: RMSNorm forward and backward walk the complete descriptors directly.
    let forward = rms_norm_forward(
        &residual_stream,
        &normalization_scale,
        3.5,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = rms_norm_backward(
        &residual_stream,
        &normalization_scale,
        &result_gradient,
        &inverse_root_mean_square,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical values survive and every output is canonical, fresh, and mutually distinct.
    assert_eq!(
        residual_stream.view_class(),
        fixtures.residual_stream.expected_class()
    );
    assert_eq!(
        normalization_scale.view_class(),
        fixtures.normalization_scale.expected_class()
    );
    assert_eq!(
        result_gradient.view_class(),
        fixtures.result_gradient.expected_class()
    );
    assert_eq!(
        inverse_root_mean_square.view_class(),
        fixtures.inverse_root_mean_square.expected_class()
    );
    assert_eq!(forward.normalized().values(), [1.5, 0.5, 1.5, 0.5]);
    assert_eq!(forward.mean_square().values(), [12.5, 12.5]);
    assert_eq!(forward.inverse_root_mean_square().values(), [0.25, 0.25]);
    assert_eq!(
        backward.input_gradient().values(),
        [0.265625, -0.0625, 0.890625, -0.3125]
    );
    assert_eq!(backward.normalization_scale_gradient().values(), [3.0, 6.0]);
    assert_fresh_outputs(
        &[
            forward.normalized(),
            forward.mean_square(),
            forward.inverse_root_mean_square(),
        ],
        &[&residual_stream, &normalization_scale],
    )?;
    assert_fresh_outputs(
        &[
            backward.input_gradient(),
            backward.normalization_scale_gradient(),
        ],
        &[
            &residual_stream,
            &normalization_scale,
            &result_gradient,
            &inverse_root_mean_square,
        ],
    )?;
    Ok(())
}

fn rms_norm_view_fixtures(
    targeted_role: RmsNormTensorRole,
    fixture_kind: ViewFixtureKind,
) -> Result<RmsNormViewFixtures, Box<dyn Error>> {
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    Ok(RmsNormViewFixtures {
        residual_stream: rank_two_view_fixture(
            &[3.0, 4.0, 3.0, 4.0],
            [2, 2],
            selected(RmsNormTensorRole::ResidualStream),
        )?,
        normalization_scale: rank_one_view_fixture(
            &[2.0, 0.5],
            selected(RmsNormTensorRole::NormalizationScale),
        )?,
        result_gradient: rank_two_view_fixture(
            &[1.0, 2.0, 3.0, 4.0],
            [2, 2],
            selected(RmsNormTensorRole::ResultGradient),
        )?,
        inverse_root_mean_square: rank_one_view_fixture(
            &[0.25, 0.25],
            selected(RmsNormTensorRole::InverseRootMeanSquare),
        )?,
    })
}

#[test]
fn should_normalize_and_apply_gain_when_binary32_inputs_match() -> Result<(), Box<dyn Error>> {
    // Given: a row whose mean-square plus epsilon has exact square root four.
    let residual_stream = binary32(&[3.0, 4.0], &[1, 2])?;
    let normalization_scale = binary32(&[2.0, 0.5], &[2])?;

    // When: gain-only RMSNorm executes with epsilon three and one half.
    let observed = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        3.5,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: activation and both retained fp32 statistics are exact.
    assert_eq!(observed.normalized().values(), [1.5, 0.5]);
    assert_eq!(observed.mean_square().values(), [12.5]);
    assert_eq!(observed.inverse_root_mean_square().values(), [0.25]);
    assert_eq!(
        observed.inverse_root_mean_square().element_data_type(),
        ElementDataType::Binary32
    );
    Ok(())
}

#[test]
fn should_keep_statistics_binary32_when_bfloat16_residuals_require_nonexact_division()
-> Result<(), Box<dyn Error>> {
    // Given: BF16-exact inputs whose divide-by-three mean is not BF16-exact.
    let residual_stream = bfloat16(&[1.0, 0.375, 0.625], &[1, 3])?;
    let normalization_scale = bfloat16(&[1.0; 3], &[3])?;
    // When: the actual educational BF16 forward retains its native RMS statistics.
    let observed = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        0.00001,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    // Then: both stored statistics are fp32 with values discriminating early BF16 rounding.
    for statistic in [observed.mean_square(), observed.inverse_root_mean_square()] {
        assert_eq!(statistic.element_data_type(), ElementDataType::Binary32);
        assert_ne!(statistic.values()[0].to_bits() & 0xffff, 0);
    }
    Ok(())
}

#[test]
fn should_store_only_activation_as_bfloat16_when_profile_is_resolved() -> Result<(), Box<dyn Error>>
{
    // Given: exactly representable bf16 operands and an exact fp32 RMS statistic.
    let residual_stream = bfloat16(&[3.0, 4.0], &[1, 2])?;
    let normalization_scale = bfloat16(&[1.0, 1.0], &[2])?;

    // When: RMSNorm evaluates through the bf16 compute-storage route.
    let observed = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        3.5,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: activation bits are bf16 while both retained statistics remain exact fp32.
    assert_eq!(
        retained_bfloat16_bits(observed.normalized()),
        [0x3F40, 0x3F80]
    );
    assert_eq!(observed.mean_square().values()[0].to_bits(), 0x4148_0000);
    assert_eq!(
        observed.inverse_root_mean_square().values()[0].to_bits(),
        0x3E80_0000
    );
    Ok(())
}

#[test]
fn should_evaluate_fresh_gradients_when_inputs_use_noncanonical_views() -> Result<(), Box<dyn Error>>
{
    // Given: transposed, offset-contiguous, and strided logical input views.
    let residual_stream_storage = binary32(&[3.0, 0.0, 4.0, 2.0], &[2, 2])?;
    let residual_stream = residual_stream_storage.view()?.transpose_rank_two()?;
    let normalization_scale_storage = binary32(&[99.0, 2.0, 0.5], &[3])?;
    let normalization_scale = normalization_scale_storage.admit_view(
        TensorShape::new(&[2])?,
        &[1],
        1,
        &[0],
        NormalizedLayoutTransform::identity(1)?,
    )?;
    let result_gradient_fixture =
        rank_two_view_fixture(&[1.0, 2.0, 3.0, 4.0], [2, 2], ViewFixtureKind::Strided)?;
    let result_gradient = result_gradient_fixture.view()?;
    let inverse_root_mean_square_storage = binary32(&[99.0, 0.25, 0.5], &[3])?;
    let inverse_root_mean_square = inverse_root_mean_square_storage.admit_view(
        TensorShape::new(&[2])?,
        &[1],
        1,
        &[0],
        NormalizedLayoutTransform::identity(1)?,
    )?;

    // When: RMSNorm backward consumes the retained fp32 inverse statistic.
    let observed = rms_norm_backward(
        &residual_stream,
        &normalization_scale,
        &result_gradient,
        &inverse_root_mean_square,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: equations, all view classes, and output ownership are exact.
    assert_eq!(
        residual_stream.view_class(),
        TensorViewClass::TransposedOrPermutedZeroOffset
    );
    assert_eq!(
        normalization_scale.view_class(),
        TensorViewClass::OffsetContiguous
    );
    assert_eq!(
        result_gradient.view_class(),
        TensorViewClass::StridedNoncontiguous
    );
    assert_eq!(
        inverse_root_mean_square.view_class(),
        TensorViewClass::OffsetContiguous
    );
    assert_eq!(
        observed.input_gradient().values(),
        [0.265625, -0.0625, 3.0, 0.5]
    );
    assert_eq!(
        observed.normalization_scale_gradient().values(),
        [0.75, 6.0]
    );
    assert_ne!(
        observed.input_gradient().view()?.storage_identity(),
        observed
            .normalization_scale_gradient()
            .view()?
            .storage_identity()
    );
    Ok(())
}

#[test]
fn should_store_only_input_gradient_as_bfloat16_when_profile_is_resolved()
-> Result<(), Box<dyn Error>> {
    // Given: exactly representable bf16 operands and an fp32 retained inverse statistic.
    let residual_stream = bfloat16(&[3.0, 4.0, 0.0, 2.0], &[2, 2])?;
    let normalization_scale = bfloat16(&[2.0, 0.5], &[2])?;
    let result_gradient = bfloat16(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let inverse_root_mean_square = binary32(&[0.25, 0.5], &[2])?;

    // When: RMSNorm backward executes under the bf16 profile.
    let observed = rms_norm_backward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        &result_gradient.view()?,
        &inverse_root_mean_square.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: activation-gradient bits are bf16 and the learned-scale gradient remains fp32.
    assert_eq!(
        retained_bfloat16_bits(observed.input_gradient()),
        [0x3E88, 0xBD80, 0x4040, 0x3F00]
    );
    assert_eq!(
        observed.normalization_scale_gradient().values(),
        [0.75, 6.0]
    );
    assert_eq!(
        observed.normalization_scale_gradient().element_data_type(),
        ElementDataType::Binary32
    );
    Ok(())
}

#[test]
fn should_accumulate_scale_gradient_in_binary32_when_inputs_use_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: a KAT whose fp32 dot product differs from per-add bf16 rounding.
    let residual_stream = bfloat16_bits(&[0x4014, 0xBFB7, 0xBF5C], &[3, 1])?;
    let normalization_scale = bfloat16(&[1.0], &[1])?;
    let result_gradient = bfloat16_bits(&[0xBDF7, 0xBE75, 0x3DE4], &[3, 1])?;
    let inverse_root_mean_square = binary32(&[1.0, 1.0, 1.0], &[3])?;

    // When: RMSNorm backward performs its learned-scale reduction.
    let observed = rms_norm_backward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        &result_gradient.view()?,
        &inverse_root_mean_square.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: the unrounded accumulator's exact fp32 code point is retained.
    assert_eq!(
        observed.normalization_scale_gradient().values()[0].to_bits(),
        0xBD05_2800
    );
    Ok(())
}

#[test]
fn should_reject_epsilon_when_positive_value_underflows_binary32() -> Result<(), Box<dyn Error>> {
    // Given: a positive binary64 epsilon below the least positive binary32 value.
    let residual_stream = binary32(&[0.0], &[1, 1])?;
    let normalization_scale = binary32(&[1.0], &[1])?;

    // When: RMSNorm binds the epsilon to its fp32 route.
    let observed = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        f64::from_bits(1),
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: zero after conversion is refused instead of silently accepted.
    assert!(matches!(observed, Err(OperatorError::InvalidEpsilon)));
    Ok(())
}

#[test]
fn should_reject_dimension_mismatch_when_retained_inverse_has_wrong_batch()
-> Result<(), Box<dyn Error>> {
    // Given: valid activation shapes paired with a short retained inverse statistic.
    let residual_stream = binary32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let normalization_scale = binary32(&[1.0, 1.0], &[2])?;
    let result_gradient = binary32(&[1.0; 4], &[2, 2])?;
    let inverse_root_mean_square = binary32(&[1.0], &[1])?;

    // When: RMSNorm backward validates its complete dimension relation.
    let observed = rms_norm_backward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        &result_gradient.view()?,
        &inverse_root_mean_square.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable dimension mismatch is returned.
    assert!(matches!(observed, Err(OperatorError::DimensionMismatch)));
    Ok(())
}

#[test]
fn should_refuse_atomically_when_root_argument_becomes_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: finite terms whose fp32 mean-square plus epsilon overflows.
    let residual_stream = binary32(&[1.5e19], &[1, 1])?;
    let normalization_scale = binary32(&[1.0], &[1])?;

    // When: RMSNorm derives the root argument in binary32.
    let observed = rms_norm_forward(
        &residual_stream.view()?,
        &normalization_scale.view()?,
        2.0e38,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the admitted route refuses instead of publishing a partial result.
    assert!(matches!(observed, Err(OperatorError::NonFiniteValue)));
    Ok(())
}
