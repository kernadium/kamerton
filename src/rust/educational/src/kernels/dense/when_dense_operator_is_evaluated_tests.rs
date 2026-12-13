//! Behavior tests for affine dense forward and reverse evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{ElementDataType, NormalizedLayoutTransform, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::super::kernel_test_support::{
    ViewFixtureKind, assert_fresh_outputs, bfloat16, bfloat16_bits, binary32,
    rank_one_view_fixture, rank_two_view_fixture, retained_bfloat16_bits,
};
use super::super::{EducationalExecutionProfile, OperatorError};
use super::dense_backward::dense_backward_raw as dense_backward;
use super::dense_forward::dense_forward_raw as dense_forward;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DenseTensorRole {
    Input,
    Weight,
    Bias,
    ResultGradient,
}

#[rstest]
#[case::input_contiguous(DenseTensorRole::Input, ViewFixtureKind::Contiguous)]
#[case::input_transposed(DenseTensorRole::Input, ViewFixtureKind::Transposed)]
#[case::input_offset(DenseTensorRole::Input, ViewFixtureKind::Offset)]
#[case::input_strided(DenseTensorRole::Input, ViewFixtureKind::Strided)]
#[case::weight_contiguous(DenseTensorRole::Weight, ViewFixtureKind::Contiguous)]
#[case::weight_transposed(DenseTensorRole::Weight, ViewFixtureKind::Transposed)]
#[case::weight_offset(DenseTensorRole::Weight, ViewFixtureKind::Offset)]
#[case::weight_strided(DenseTensorRole::Weight, ViewFixtureKind::Strided)]
#[case::bias_contiguous(DenseTensorRole::Bias, ViewFixtureKind::Contiguous)]
#[case::bias_offset(DenseTensorRole::Bias, ViewFixtureKind::Offset)]
#[case::bias_strided(DenseTensorRole::Bias, ViewFixtureKind::Strided)]
#[case::result_gradient_contiguous(DenseTensorRole::ResultGradient, ViewFixtureKind::Contiguous)]
#[case::result_gradient_transposed(DenseTensorRole::ResultGradient, ViewFixtureKind::Transposed)]
#[case::result_gradient_offset(DenseTensorRole::ResultGradient, ViewFixtureKind::Offset)]
#[case::result_gradient_strided(DenseTensorRole::ResultGradient, ViewFixtureKind::Strided)]
fn should_preserve_dense_results_when_each_realizable_view_class_occupies_each_tensor_role(
    #[case] targeted_role: DenseTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one targeted dense role uses one admitted class while all peer roles are canonical.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let input_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(DenseTensorRole::Input),
    )?;
    let weight_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(DenseTensorRole::Weight),
    )?;
    let bias_fixture = rank_one_view_fixture(&[0.5, -0.5], selected(DenseTensorRole::Bias))?;
    let result_gradient_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(DenseTensorRole::ResultGradient),
    )?;
    let input = input_fixture.view()?;
    let weight = weight_fixture.view()?;
    let bias = bias_fixture.view()?;
    let result_gradient = result_gradient_fixture.view()?;

    // When: dense forward and backward walk the complete descriptors directly.
    let forward = dense_forward(
        &input,
        &weight,
        &bias,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = dense_backward(
        &input,
        &weight,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical values survive and every output is canonical, fresh, and mutually distinct.
    assert_eq!(input.view_class(), input_fixture.expected_class());
    assert_eq!(weight.view_class(), weight_fixture.expected_class());
    assert_eq!(bias.view_class(), bias_fixture.expected_class());
    assert_eq!(
        result_gradient.view_class(),
        result_gradient_fixture.expected_class()
    );
    assert_eq!(forward.result().values(), [5.5, 10.5, 11.5, 24.5]);
    assert_eq!(backward.input_gradient().values(), [7.0, 10.0, 15.0, 22.0]);
    assert_eq!(
        backward.weight_gradient().values(),
        [10.0, 14.0, 14.0, 20.0]
    );
    assert_eq!(backward.bias_gradient().values(), [4.0, 6.0]);
    assert_fresh_outputs(&[forward.result()], &[&input, &weight, &bias])?;
    assert_fresh_outputs(
        &[
            backward.input_gradient(),
            backward.weight_gradient(),
            backward.bias_gradient(),
        ],
        &[&input, &weight, &result_gradient],
    )?;
    Ok(())
}

#[test]
fn should_project_and_broadcast_bias_when_binary32_shapes_match() -> Result<(), Box<dyn Error>> {
    // Given: two input rows, an [output,input] weight, and one bias per output.
    let input = binary32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let weight = binary32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2])?;
    let bias = binary32(&[0.5, -1.0, 2.0], &[3])?;

    // When: the affine output head evaluates through the binary32 route.
    let observed = dense_forward(
        &input.view()?,
        &weight.view()?,
        &bias.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: weight orientation, broadcast bias, direct routing, and fresh storage are exact.
    assert_eq!(
        observed.result().values(),
        [5.5_f32, 10.0, 19.0, 11.5, 24.0, 41.0]
    );
    assert_eq!(observed.materialization_record_count(), 0);
    assert_ne!(
        input.view()?.storage_identity(),
        observed.result().view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_store_only_affine_result_when_bfloat16_bias_is_added() -> Result<(), Box<dyn Error>> {
    // Given: exact inputs distinguish GRAPH-001's final store from a pre-bias store.
    let input = bfloat16_bits(&[0x3E07], &[1, 1])?;
    let weight = bfloat16_bits(&[0x3E4D], &[1, 1])?;
    let bias = bfloat16_bits(&[0x3E8F], &[1])?;

    // When: the complete binary32 dot product receives bias before its one bf16 store.
    let observed = dense_forward(
        &input.view()?,
        &weight.view()?,
        &bias.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: independent scalar evaluation gives 0x3e9d, not the split-store code 0x3e9c.
    assert_eq!(retained_bfloat16_bits(observed.result()), [0x3E9D]);
    assert_eq!(
        observed.result().element_data_type(),
        ElementDataType::BFloat16
    );
    Ok(())
}

#[test]
fn should_evaluate_fresh_gradients_when_inputs_use_noncanonical_views() -> Result<(), Box<dyn Error>>
{
    // Given: transposed, offset-contiguous, and strided views with compatible logical shapes.
    let input_storage = binary32(&[1.0, 3.0, 2.0, 4.0], &[2, 2])?;
    let input = input_storage.view()?.transpose_rank_two()?;
    let weight_storage = binary32(&[99.0, 1.0, 2.0, 3.0, 4.0], &[5])?;
    let weight = weight_storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[2, 1],
        1,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;
    let gradient_storage = binary32(&[1.0, 2.0, 99.0, 3.0, 4.0], &[5])?;
    let result_gradient = gradient_storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[3, 1],
        0,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;

    // When: dense reverse evaluation addresses every view directly.
    let observed = dense_backward(
        &input,
        &weight,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: equations, view classes, and three-way fresh ownership are exact.
    assert_eq!(
        input.view_class(),
        TensorViewClass::TransposedOrPermutedZeroOffset
    );
    assert_eq!(weight.view_class(), TensorViewClass::OffsetContiguous);
    assert_eq!(
        result_gradient.view_class(),
        TensorViewClass::StridedNoncontiguous
    );
    assert_eq!(observed.input_gradient().values(), [7.0, 10.0, 15.0, 22.0]);
    assert_eq!(
        observed.weight_gradient().values(),
        [10.0, 14.0, 14.0, 20.0]
    );
    assert_eq!(observed.bias_gradient().values(), [4.0, 6.0]);
    assert_ne!(
        observed.weight_gradient().view()?.storage_identity(),
        observed.bias_gradient().view()?.storage_identity()
    );
    Ok(())
}

#[test]
fn should_accept_finite_affine_result_when_prebias_bfloat16_store_would_overflow()
-> Result<(), Box<dyn Error>> {
    // Given: the wide dot product exceeds bf16's final rounding threshold, but bias cancels it.
    let input = bfloat16_bits(&[0x7F7F, 0x7F7F], &[1, 2])?;
    let weight = bfloat16_bits(&[0x3F80, 0x3B80], &[1, 2])?;
    let bias = bfloat16_bits(&[0xFF7F], &[1])?;

    // When: affine evaluation keeps the binary32 dot product internal until bias addition.
    let observed = dense_forward(
        &input.view()?,
        &weight.view()?,
        &bias.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: direct binary32 arithmetic and one final bf16 store produce the finite code 0x7b7f.
    assert_eq!(retained_bfloat16_bits(observed.result()), [0x7B7F]);
    Ok(())
}

#[test]
fn should_accumulate_parameter_gradients_in_binary32_when_inputs_use_bfloat16()
-> Result<(), Box<dyn Error>> {
    // Given: a KAT that differs from per-add bf16 rounding for both parameter reductions.
    let input = bfloat16_bits(&[0x4014, 0xBFB7, 0xBF5C], &[3, 1])?;
    let weight = bfloat16(&[1.0], &[1, 1])?;
    let result_gradient = bfloat16_bits(&[0xBDF7, 0xBE75, 0x3DE4], &[3, 1])?;

    // When: dense backward uses bf16 activation stores and fp32 parameter reductions.
    let observed = dense_backward(
        &input.view()?,
        &weight.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: input bits round to bf16 while weight and bias sums retain exact fp32 bits.
    assert_eq!(
        retained_bfloat16_bits(observed.input_gradient()),
        [0xBDF7, 0xBE75, 0x3DE4]
    );
    assert_eq!(
        observed.weight_gradient().values()[0].to_bits(),
        0xBD05_2800
    );
    assert_eq!(observed.bias_gradient().values()[0].to_bits(), 0xBE7E_8000);
    Ok(())
}

#[test]
fn should_reject_dimension_mismatch_when_dense_shapes_are_incompatible()
-> Result<(), Box<dyn Error>> {
    // Given: a result gradient whose output width differs from the weight output width.
    let input = binary32(&[1.0, 2.0], &[1, 2])?;
    let weight = binary32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let result_gradient = binary32(&[1.0], &[1, 1])?;

    // When: dense backward validates the complete dimension relation.
    let observed = dense_backward(
        &input.view()?,
        &weight.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable dimension mismatch is returned before evaluation.
    assert!(matches!(observed, Err(OperatorError::DimensionMismatch)));
    Ok(())
}

#[test]
fn should_reject_profile_mismatch_when_dense_storage_is_binary32() -> Result<(), Box<dyn Error>> {
    // Given: compatible binary32 operands paired with the bf16 execution profile.
    let scalar_matrix = binary32(&[1.0], &[1, 1])?;
    let scalar_bias = binary32(&[0.0], &[1])?;

    // When: dense forward authenticates its closed monomorphic route.
    let observed = dense_forward(
        &scalar_matrix.view()?,
        &scalar_matrix.view()?,
        &scalar_bias.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    );

    // Then: silent dtype substitution is refused.
    assert!(matches!(
        observed,
        Err(OperatorError::UnsupportedViewOrDType)
    ));
    Ok(())
}
