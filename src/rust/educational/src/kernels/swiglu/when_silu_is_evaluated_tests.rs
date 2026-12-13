//! Behavior tests for branch-stable SiLU forward and reverse evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{NormalizedLayoutTransform, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::super::kernel_test_support::{
    ViewFixtureKind, assert_fresh_outputs, bfloat16, binary32, rank_two_view_fixture,
    retained_bfloat16_bits,
};
use super::super::{EducationalExecutionProfile, OperatorError};
use super::silu_backward::silu_backward_raw as silu_backward;
use super::silu_forward::silu_forward_raw as silu_forward;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SiluTensorRole {
    GateProjection,
    ResultGradient,
}

#[rstest]
#[case::gate_projection_contiguous(SiluTensorRole::GateProjection, ViewFixtureKind::Contiguous)]
#[case::gate_projection_transposed(SiluTensorRole::GateProjection, ViewFixtureKind::Transposed)]
#[case::gate_projection_offset(SiluTensorRole::GateProjection, ViewFixtureKind::Offset)]
#[case::gate_projection_strided(SiluTensorRole::GateProjection, ViewFixtureKind::Strided)]
#[case::result_gradient_contiguous(SiluTensorRole::ResultGradient, ViewFixtureKind::Contiguous)]
#[case::result_gradient_transposed(SiluTensorRole::ResultGradient, ViewFixtureKind::Transposed)]
#[case::result_gradient_offset(SiluTensorRole::ResultGradient, ViewFixtureKind::Offset)]
#[case::result_gradient_strided(SiluTensorRole::ResultGradient, ViewFixtureKind::Strided)]
fn should_preserve_silu_results_when_each_view_class_occupies_each_tensor_role(
    #[case] targeted_role: SiluTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one targeted SiLU role uses one admitted class while its peer remains canonical.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let gate_projection_fixture = rank_two_view_fixture(
        &[-1.0, 0.0, 1.0, 2.0],
        [2, 2],
        selected(SiluTensorRole::GateProjection),
    )?;
    let result_gradient_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(SiluTensorRole::ResultGradient),
    )?;
    let gate_projection = gate_projection_fixture.view()?;
    let result_gradient = result_gradient_fixture.view()?;
    let canonical_gate_projection = binary32(&[-1.0, 0.0, 1.0, 2.0], &[2, 2])?;
    let canonical_result_gradient = binary32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;

    // When: SiLU forward and backward walk the complete descriptors directly.
    let forward = silu_forward(
        &gate_projection,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = silu_backward(
        &gate_projection,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let canonical_forward = silu_forward(
        &canonical_gate_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let canonical_backward = silu_backward(
        &canonical_gate_projection.view()?,
        &canonical_result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical results match canonical evaluation and both outputs own fresh storage.
    assert_eq!(
        gate_projection.view_class(),
        gate_projection_fixture.expected_class()
    );
    assert_eq!(
        result_gradient.view_class(),
        result_gradient_fixture.expected_class()
    );
    assert_eq!(forward.values(), canonical_forward.values());
    assert_eq!(backward.values(), canonical_backward.values());
    assert_fresh_outputs(&[&forward], &[&gate_projection])?;
    assert_fresh_outputs(&[&backward], &[&gate_projection, &result_gradient])?;
    Ok(())
}

#[test]
fn should_remain_finite_when_gate_magnitudes_are_large() -> Result<(), Box<dyn Error>> {
    // Given: large finite gate values on both sides of signed zero.
    let gate_projection = binary32(&[-100.0, -0.0, 0.0, 100.0], &[2, 1, 2])?;

    // When: SiLU evaluates through sign-selected stable sigmoid branches.
    let observed = silu_forward(
        &gate_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: rank, finiteness, signed zeros, and both asymptotic branches are retained.
    assert_eq!(observed.shape().dimensions(), [2, 1, 2]);
    assert!(observed.values().iter().all(|value| value.is_finite()));
    assert_eq!(observed.values()[1].to_bits(), 0x8000_0000);
    assert_eq!(observed.values()[2].to_bits(), 0x0000_0000);
    assert_eq!(observed.values()[3], 100.0);
    let negative_bits = observed.values()[0].to_bits();
    assert_eq!(negative_bits & 0x8000_0000, 0x8000_0000);
    assert_eq!(negative_bits & 0x7F80_0000, 0);
    assert_ne!(negative_bits & 0x007F_FFFF, 0);
    Ok(())
}

#[test]
fn should_round_silu_result_when_bfloat16_profile_is_resolved() -> Result<(), Box<dyn Error>> {
    // Given: exact bf16 gates at minus one, zero, and plus one.
    let gate_projection = bfloat16(&[-1.0, 0.0, 1.0], &[1, 3])?;

    // When: SiLU evaluates and stores through the bf16 route.
    let observed = silu_forward(
        &gate_projection.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: the independently pinned rounded code points are retained.
    assert_eq!(retained_bfloat16_bits(&observed), [0xBE8A, 0x0000, 0x3F3B]);
    Ok(())
}

#[test]
fn should_differentiate_scalar_when_rank_zero_shape_is_admitted() -> Result<(), Box<dyn Error>> {
    // Given: a scalar zero gate and scalar result gradient two.
    let gate_projection = binary32(&[0.0], &[])?;
    let result_gradient = binary32(&[2.0], &[])?;

    // When: SiLU backward evaluates the rank-zero logical element.
    let observed = silu_backward(
        &gate_projection.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: the derivative is one, the rank is preserved, and storage is fresh.
    assert_eq!(observed.shape().rank(), 0);
    assert_eq!(observed.values(), [1.0]);
    assert_ne!(
        gate_projection.view()?.storage_identity(),
        observed.view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_differentiate_every_element_when_views_are_noncanonical() -> Result<(), Box<dyn Error>> {
    // Given: a transposed zero gate and a strided result-gradient view.
    let gate_projection_storage = binary32(&[0.0; 4], &[2, 2])?;
    let gate_projection = gate_projection_storage.view()?.transpose_rank_two()?;
    let result_gradient_storage = binary32(&[2.0, 4.0, 99.0, 6.0, 8.0], &[5])?;
    let result_gradient = result_gradient_storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[3, 1],
        0,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;

    // When: reverse evaluation walks both logical views without materialization.
    let observed = silu_backward(
        &gate_projection,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: half-gradients and both noncanonical classifications are exact.
    assert_eq!(
        gate_projection.view_class(),
        TensorViewClass::TransposedOrPermutedZeroOffset
    );
    assert_eq!(
        result_gradient.view_class(),
        TensorViewClass::StridedNoncontiguous
    );
    assert_eq!(observed.values(), [1.0, 2.0, 3.0, 4.0]);
    Ok(())
}

#[test]
fn should_reject_shape_mismatch_when_silu_inputs_have_equal_element_counts()
-> Result<(), Box<dyn Error>> {
    // Given: equal element counts arranged as rank-one and rank-two tensors.
    let gate_projection = binary32(&[0.0, 0.0], &[2])?;
    let result_gradient = binary32(&[1.0, 1.0], &[1, 2])?;

    // When: SiLU backward validates the complete logical shape.
    let observed = silu_backward(
        &gate_projection.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable shape-mismatch identity is returned.
    assert!(matches!(observed, Err(OperatorError::ShapeMismatch)));
    Ok(())
}

#[test]
fn should_reject_profile_mismatch_when_silu_storage_is_binary32() -> Result<(), Box<dyn Error>> {
    // Given: one finite binary32 gate paired with the bf16 profile.
    let gate_projection = binary32(&[1.0], &[1, 1])?;

    // When: SiLU authenticates its closed storage route.
    let observed = silu_forward(
        &gate_projection.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    );

    // Then: silent dtype substitution is refused.
    assert!(matches!(
        observed,
        Err(OperatorError::UnsupportedViewOrDType)
    ));
    Ok(())
}
