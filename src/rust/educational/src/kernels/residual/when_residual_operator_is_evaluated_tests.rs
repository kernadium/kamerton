//! Behavior tests for residual forward addition and reverse copies.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{NormalizedLayoutTransform, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::super::kernel_test_support::{
    ViewFixtureKind, assert_fresh_outputs, bfloat16, bfloat16_bits, binary32,
    rank_two_view_fixture, retained_bfloat16_bits,
};
use super::super::{
    EducationalExecutionProfile, OperatorError, residual_backward, residual_forward,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResidualTensorRole {
    ResidualStream,
    DownProjection,
    ResultGradient,
}

#[rstest]
#[case::residual_stream_contiguous(ResidualTensorRole::ResidualStream, ViewFixtureKind::Contiguous)]
#[case::residual_stream_transposed(ResidualTensorRole::ResidualStream, ViewFixtureKind::Transposed)]
#[case::residual_stream_offset(ResidualTensorRole::ResidualStream, ViewFixtureKind::Offset)]
#[case::residual_stream_strided(ResidualTensorRole::ResidualStream, ViewFixtureKind::Strided)]
#[case::down_projection_contiguous(ResidualTensorRole::DownProjection, ViewFixtureKind::Contiguous)]
#[case::down_projection_transposed(ResidualTensorRole::DownProjection, ViewFixtureKind::Transposed)]
#[case::down_projection_offset(ResidualTensorRole::DownProjection, ViewFixtureKind::Offset)]
#[case::down_projection_strided(ResidualTensorRole::DownProjection, ViewFixtureKind::Strided)]
#[case::result_gradient_contiguous(ResidualTensorRole::ResultGradient, ViewFixtureKind::Contiguous)]
#[case::result_gradient_transposed(ResidualTensorRole::ResultGradient, ViewFixtureKind::Transposed)]
#[case::result_gradient_offset(ResidualTensorRole::ResultGradient, ViewFixtureKind::Offset)]
#[case::result_gradient_strided(ResidualTensorRole::ResultGradient, ViewFixtureKind::Strided)]
fn should_preserve_residual_results_when_each_view_class_occupies_each_tensor_role(
    #[case] targeted_role: ResidualTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one targeted residual role uses one admitted class while peers remain canonical.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let residual_stream_fixture = rank_two_view_fixture(
        &[1.0, -2.0, 3.0, 4.0],
        [2, 2],
        selected(ResidualTensorRole::ResidualStream),
    )?;
    let down_projection_fixture = rank_two_view_fixture(
        &[0.5, 4.0, -1.0, 2.0],
        [2, 2],
        selected(ResidualTensorRole::DownProjection),
    )?;
    let result_gradient_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(ResidualTensorRole::ResultGradient),
    )?;
    let residual_stream = residual_stream_fixture.view()?;
    let down_projection = down_projection_fixture.view()?;
    let result_gradient = result_gradient_fixture.view()?;

    // When: residual forward and backward walk the complete descriptors directly.
    let forward = residual_forward(
        &residual_stream,
        &down_projection,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = residual_backward(
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical values survive and outputs are canonical, fresh, and mutually distinct.
    assert_eq!(
        residual_stream.view_class(),
        residual_stream_fixture.expected_class()
    );
    assert_eq!(
        down_projection.view_class(),
        down_projection_fixture.expected_class()
    );
    assert_eq!(
        result_gradient.view_class(),
        result_gradient_fixture.expected_class()
    );
    assert_eq!(forward.values(), [1.5, 2.0, 2.0, 6.0]);
    assert_eq!(
        backward.residual_stream_gradient().values(),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        backward.down_projection_gradient().values(),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_fresh_outputs(&[&forward], &[&residual_stream, &down_projection])?;
    assert_fresh_outputs(
        &[
            backward.residual_stream_gradient(),
            backward.down_projection_gradient(),
        ],
        &[&result_gradient],
    )?;
    Ok(())
}

#[test]
fn should_add_block_delta_when_binary32_shapes_match() -> Result<(), Box<dyn Error>> {
    // Given: one residual row and one same-shaped block delta.
    let residual_stream = binary32(&[1.0, -2.0, 3.0], &[1, 3])?;
    let down_projection = binary32(&[0.5, 4.0, -1.0], &[1, 3])?;

    // When: residual forward performs the graph addition.
    let observed = residual_forward(
        &residual_stream.view()?,
        &down_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: the exact sum is stored once in fresh row-major storage.
    assert_eq!(observed.values(), [1.5, 2.0, 2.0]);
    assert_ne!(
        residual_stream.view()?.storage_identity(),
        observed.view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_round_residual_sum_when_bfloat16_profile_is_resolved() -> Result<(), Box<dyn Error>> {
    // Given: exactly representable bf16 residual and delta values.
    let residual_stream = bfloat16(&[1.5, -1.0], &[1, 2])?;
    let down_projection = bfloat16(&[0.5, 0.25], &[1, 2])?;

    // When: residual addition executes through the bf16 route.
    let observed = residual_forward(
        &residual_stream.view()?,
        &down_projection.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: both exact sum code points are retained.
    assert_eq!(retained_bfloat16_bits(&observed), [0x4000, 0xBF40]);
    Ok(())
}

#[test]
fn should_produce_fresh_copies_when_result_gradient_is_strided() -> Result<(), Box<dyn Error>> {
    // Given: a supported strided next-residual-stream gradient.
    let storage = binary32(&[1.0, -2.0, 99.0, 3.0, 4.0], &[5])?;
    let result_gradient = storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[3, 1],
        0,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;

    // When: residual backward duplicates the logical gradient for both graph edges.
    let observed = residual_backward(
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: values are exact and all three storage identities differ.
    assert_eq!(
        result_gradient.view_class(),
        TensorViewClass::StridedNoncontiguous
    );
    assert_eq!(
        observed.residual_stream_gradient().values(),
        [1.0, -2.0, 3.0, 4.0]
    );
    assert_eq!(
        observed.down_projection_gradient().values(),
        [1.0, -2.0, 3.0, 4.0]
    );
    assert_ne!(
        observed
            .residual_stream_gradient()
            .view()?
            .storage_identity(),
        observed
            .down_projection_gradient()
            .view()?
            .storage_identity()
    );
    Ok(())
}

#[test]
fn should_preserve_finite_bits_when_bfloat16_gradients_are_copied() -> Result<(), Box<dyn Error>> {
    // Given: finite bf16 values including negative zero and the least positive subnormal.
    let result_gradient = bfloat16_bits(&[0x8000, 0x0001, 0x3F80, 0xBF80], &[2, 2])?;

    // When: residual backward performs both fresh bf16 stores.
    let observed = residual_backward(
        &result_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: both result tensors retain every exact finite code point.
    let expected = [0x8000, 0x0001, 0x3F80, 0xBF80];
    assert_eq!(
        retained_bfloat16_bits(observed.residual_stream_gradient()),
        expected
    );
    assert_eq!(
        retained_bfloat16_bits(observed.down_projection_gradient()),
        expected
    );
    Ok(())
}

#[test]
fn should_reject_dimension_mismatch_when_residual_shapes_differ() -> Result<(), Box<dyn Error>> {
    // Given: rank-two residual operands with different widths.
    let residual_stream = binary32(&[1.0, 2.0], &[1, 2])?;
    let down_projection = binary32(&[1.0], &[1, 1])?;

    // When: residual forward validates its complete shape relation.
    let observed = residual_forward(
        &residual_stream.view()?,
        &down_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable dimension mismatch is returned.
    assert!(matches!(observed, Err(OperatorError::DimensionMismatch)));
    Ok(())
}

#[test]
fn should_reject_nonfinite_value_when_residual_gradient_is_invalid() -> Result<(), Box<dyn Error>> {
    // Given: one nonfinite value in an otherwise admitted rank-two gradient.
    let result_gradient = binary32(&[1.0, f32::INFINITY], &[1, 2])?;

    // When: residual backward reaches the finite numerical boundary.
    let observed = residual_backward(
        &result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: no partial result object is published.
    assert!(matches!(observed, Err(OperatorError::NonFiniteValue)));
    Ok(())
}

#[test]
fn should_reject_rank_mismatch_when_residual_gradient_is_rank_one() -> Result<(), Box<dyn Error>> {
    // Given: a rank-one next-residual-stream gradient.
    let result_gradient = binary32(&[1.0, 2.0], &[2])?;

    // When: residual backward validates its graph rank.
    let observed = residual_backward(
        &result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable rank mismatch is returned.
    assert!(matches!(observed, Err(OperatorError::RankMismatch)));
    Ok(())
}
