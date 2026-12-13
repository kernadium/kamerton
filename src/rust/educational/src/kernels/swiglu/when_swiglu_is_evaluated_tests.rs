//! Behavior tests for compound raw-gate SwiGLU forward and reverse evaluation.

use std::error::Error;

use rstest::rstest;

use crate::data_type::{NormalizedLayoutTransform, TensorViewClass};
use kamerton_contracts::v1::TensorShape;

use super::super::kernel_test_support::{
    ViewFixtureKind, assert_fresh_outputs, bfloat16, bfloat16_bits, binary32,
    rank_two_view_fixture, retained_bfloat16_bits,
};
use super::super::{EducationalExecutionProfile, KernelStorage, OperatorError};
use super::silu_backward::silu_backward_raw as silu_backward;
use super::silu_forward::silu_forward_raw as silu_forward;
use super::swiglu_backward::swiglu_backward_raw as swiglu_backward;
use super::swiglu_forward::swiglu_forward_raw as swiglu_forward;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SwiGluTensorRole {
    UpProjection,
    GateProjection,
    ResultGradient,
}

#[rstest]
#[case::up_projection_contiguous(SwiGluTensorRole::UpProjection, ViewFixtureKind::Contiguous)]
#[case::up_projection_transposed(SwiGluTensorRole::UpProjection, ViewFixtureKind::Transposed)]
#[case::up_projection_offset(SwiGluTensorRole::UpProjection, ViewFixtureKind::Offset)]
#[case::up_projection_strided(SwiGluTensorRole::UpProjection, ViewFixtureKind::Strided)]
#[case::gate_projection_contiguous(SwiGluTensorRole::GateProjection, ViewFixtureKind::Contiguous)]
#[case::gate_projection_transposed(SwiGluTensorRole::GateProjection, ViewFixtureKind::Transposed)]
#[case::gate_projection_offset(SwiGluTensorRole::GateProjection, ViewFixtureKind::Offset)]
#[case::gate_projection_strided(SwiGluTensorRole::GateProjection, ViewFixtureKind::Strided)]
#[case::result_gradient_contiguous(SwiGluTensorRole::ResultGradient, ViewFixtureKind::Contiguous)]
#[case::result_gradient_transposed(SwiGluTensorRole::ResultGradient, ViewFixtureKind::Transposed)]
#[case::result_gradient_offset(SwiGluTensorRole::ResultGradient, ViewFixtureKind::Offset)]
#[case::result_gradient_strided(SwiGluTensorRole::ResultGradient, ViewFixtureKind::Strided)]
fn should_preserve_swiglu_results_when_each_view_class_occupies_each_tensor_role(
    #[case] targeted_role: SwiGluTensorRole,
    #[case] fixture_kind: ViewFixtureKind,
) -> Result<(), Box<dyn Error>> {
    // Given: one targeted SwiGLU role uses one admitted class while peers remain canonical.
    let selected = |role| {
        if targeted_role == role {
            fixture_kind
        } else {
            ViewFixtureKind::Contiguous
        }
    };
    let up_projection_fixture = rank_two_view_fixture(
        &[2.0, 3.0, 4.0, 5.0],
        [2, 2],
        selected(SwiGluTensorRole::UpProjection),
    )?;
    let gate_projection_fixture = rank_two_view_fixture(
        &[0.0, -0.0, 128.0, -128.0],
        [2, 2],
        selected(SwiGluTensorRole::GateProjection),
    )?;
    let result_gradient_fixture = rank_two_view_fixture(
        &[1.0, 2.0, 3.0, 4.0],
        [2, 2],
        selected(SwiGluTensorRole::ResultGradient),
    )?;
    let up_projection = up_projection_fixture.view()?;
    let gate_projection = gate_projection_fixture.view()?;
    let result_gradient = result_gradient_fixture.view()?;

    // When: SwiGLU forward and backward walk the complete descriptors directly.
    let forward = swiglu_forward(
        &up_projection,
        &gate_projection,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;
    let backward = swiglu_backward(
        &up_projection,
        &gate_projection,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: logical values survive and outputs are canonical, fresh, and mutually distinct.
    assert_eq!(
        up_projection.view_class(),
        up_projection_fixture.expected_class()
    );
    assert_eq!(
        gate_projection.view_class(),
        gate_projection_fixture.expected_class()
    );
    assert_eq!(
        result_gradient.view_class(),
        result_gradient_fixture.expected_class()
    );
    assert_eq!(forward.values(), [0.0, -0.0, 512.0, -0.0]);
    assert_eq!(
        backward.up_projection_gradient().values(),
        [0.0, -0.0, 384.0, -0.0]
    );
    assert_eq!(
        backward.gate_projection_gradient().values(),
        [1.0, 3.0, 12.0, 0.0]
    );
    assert_fresh_outputs(&[&forward], &[&up_projection, &gate_projection])?;
    assert_fresh_outputs(
        &[
            backward.up_projection_gradient(),
            backward.gate_projection_gradient(),
        ],
        &[&up_projection, &gate_projection, &result_gradient],
    )?;
    Ok(())
}

#[test]
fn should_preserve_declared_signed_zero_products_when_shapes_match() -> Result<(), Box<dyn Error>> {
    // Given: exact up values and signed-zero gate inputs.
    let up_projection = binary32(&[2.0, -3.0], &[1, 2])?;
    let gate_projection = binary32(&[0.0, -0.0], &[1, 2])?;

    // When: compound SwiGLU consumes the raw signed-zero gates.
    let observed = swiglu_forward(
        &up_projection.view()?,
        &gate_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: the retained gate and gated products have their exact zero signs.
    assert_eq!(gate_projection.values()[0].to_bits(), 0x0000_0000);
    assert_eq!(gate_projection.values()[1].to_bits(), 0x8000_0000);
    assert_eq!(observed.values()[0].to_bits(), 0x0000_0000);
    assert_eq!(observed.values()[1].to_bits(), 0x0000_0000);
    Ok(())
}

#[test]
fn should_store_only_compound_output_when_bfloat16_profile_is_resolved()
-> Result<(), Box<dyn Error>> {
    // Given: raw bf16 inputs distinguish one output store from a stored SiLU intermediate.
    let up_projection = bfloat16(&[3.0], &[1, 1])?;
    let gate_projection = bfloat16(&[0.5], &[1, 1])?;

    // When: compound SwiGLU and the counterfactual split expression are both evaluated.
    let stored_silu = silu_forward(
        &gate_projection.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    let observed = swiglu_forward(
        &up_projection.view()?,
        &gate_projection.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    let split = <crate::data_type::BFloat16 as KernelStorage>::store(
        3.0 * <crate::data_type::BFloat16 as KernelStorage>::load(stored_silu.values()[0])?,
    )?;

    // Then: direct scalar GRAPH-001 derivation fixes 0x3f6f, rejecting split-store 0x3f6e.
    assert_eq!(retained_bfloat16_bits(&observed), [0x3F6F]);
    assert_eq!(split.to_bits(), 0x3F6E);
    Ok(())
}

#[test]
fn should_evaluate_fresh_gradients_when_inputs_use_noncanonical_views() -> Result<(), Box<dyn Error>>
{
    // Given: transposed, offset-contiguous, and strided views with identical shapes.
    let up_projection_storage = binary32(&[2.0, 4.0, 3.0, 5.0], &[2, 2])?;
    let up_projection = up_projection_storage.view()?.transpose_rank_two()?;
    let gate_projection_storage = binary32(&[99.0, 0.0, -0.0, 128.0, -128.0], &[5])?;
    let gate_projection = gate_projection_storage.admit_view(
        TensorShape::new(&[2, 2])?,
        &[2, 1],
        1,
        &[0, 1],
        NormalizedLayoutTransform::identity(2)?,
    )?;
    let result_gradient_fixture =
        rank_two_view_fixture(&[1.0, 2.0, 3.0, 4.0], [2, 2], ViewFixtureKind::Strided)?;
    let result_gradient = result_gradient_fixture.view()?;

    // When: SwiGLU backward walks each logical view directly.
    let observed = swiglu_backward(
        &up_projection,
        &gate_projection,
        &result_gradient,
        EducationalExecutionProfile::Binary32Diagnostic,
    )?;

    // Then: exact products, view classes, and two-way fresh ownership are preserved.
    assert_eq!(
        up_projection.view_class(),
        TensorViewClass::TransposedOrPermutedZeroOffset
    );
    assert_eq!(
        gate_projection.view_class(),
        TensorViewClass::OffsetContiguous
    );
    assert_eq!(
        result_gradient.view_class(),
        TensorViewClass::StridedNoncontiguous
    );
    assert_eq!(
        observed.up_projection_gradient().values(),
        [0.0, -0.0, 384.0, -0.0]
    );
    assert_eq!(
        observed.gate_projection_gradient().values(),
        [1.0, 3.0, 12.0, 0.0]
    );
    assert_ne!(
        observed.up_projection_gradient().view()?.storage_identity(),
        observed
            .gate_projection_gradient()
            .view()?
            .storage_identity()
    );
    Ok(())
}

#[test]
fn should_store_both_gradients_when_bfloat16_profile_is_resolved() -> Result<(), Box<dyn Error>> {
    // Given: exactly representable bf16 up, gate, and result-gradient values.
    let up_projection = bfloat16(&[3.0], &[1, 1])?;
    let gate_projection = bfloat16(&[0.5], &[1, 1])?;
    let result_gradient = bfloat16(&[2.0], &[1, 1])?;

    // When: SwiGLU backward executes under the bf16 route.
    let observed = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: both declared operation outputs round into the resolved bf16 representation.
    assert_eq!(
        retained_bfloat16_bits(observed.up_projection_gradient()),
        [0x3F1F]
    );
    assert_eq!(
        retained_bfloat16_bits(observed.gate_projection_gradient()),
        [0x408E]
    );
    Ok(())
}

#[test]
fn should_store_only_final_gradients_when_bfloat16_graph_backward_is_composed()
-> Result<(), Box<dyn Error>> {
    // Given: a directed bf16 discriminator where an intermediate bf16 store changes the result.
    let gate_projection = bfloat16_bits(&[0x3F74], &[1, 1])?;
    let up_projection = bfloat16_bits(&[0xBFC5], &[1, 1])?;
    let result_gradient = bfloat16_bits(&[0xBF38], &[1, 1])?;
    // When: compound SwiGLU computes both raw-projection gradients without an intermediate store.
    let branch_gradients = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    let stored_incoming_product = bfloat16(&[1.109375], &[1, 1])?;
    let split_gate_gradient = silu_backward(
        &gate_projection.view()?,
        &stored_incoming_product.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: independent GRAPH-001 scalar evaluation gives 0x3f81, rejecting split-store 0x3f82.
    assert_eq!(
        retained_bfloat16_bits(branch_gradients.gate_projection_gradient()),
        [0x3F81]
    );
    assert_eq!(retained_bfloat16_bits(&split_gate_gradient), [0x3F82]);
    Ok(())
}

#[test]
fn should_reject_intermediate_product_store_when_gate_derivative_is_internal()
-> Result<(), Box<dyn Error>> {
    // Given: retained exact up/gradient inputs and the actual SiLU derivative at raw gate one.
    let up_projection = bfloat16(&[8.5625], &[1, 1])?;
    let gated_activation_gradient = bfloat16(&[1.609375], &[1, 1])?;
    let gate_projection = bfloat16(&[1.0], &[1, 1])?;

    // When: compound reverse evaluation and an explicit split-store counterfactual execute.
    let branch_gradients = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &gated_activation_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;
    let stored_incoming_product = bfloat16(&[8.5625 * 1.609375], &[1, 1])?;
    let split = silu_backward(
        &gate_projection.view()?,
        &stored_incoming_product.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    )?;

    // Then: independent scalar derivation fixes 0x414d, distinct from split-store 0x414c.
    assert_eq!(
        retained_bfloat16_bits(branch_gradients.gate_projection_gradient()),
        [0x414D]
    );
    assert_eq!(retained_bfloat16_bits(&split), [0x414C]);
    Ok(())
}

#[test]
fn should_reject_dimension_mismatch_when_swiglu_shapes_differ() -> Result<(), Box<dyn Error>> {
    // Given: up and gate projections with different intermediate widths.
    let up_projection = binary32(&[1.0, 2.0], &[1, 2])?;
    let gate_projection = binary32(&[1.0], &[1, 1])?;

    // When: SwiGLU forward validates its complete branch relation.
    let observed = swiglu_forward(
        &up_projection.view()?,
        &gate_projection.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: the stable dimension mismatch is returned.
    assert!(matches!(observed, Err(OperatorError::DimensionMismatch)));
    Ok(())
}

#[test]
fn should_reject_rank_mismatch_when_swiglu_input_is_rank_one() -> Result<(), Box<dyn Error>> {
    // Given: one rank-one up projection beside rank-two peers.
    let up_projection = binary32(&[1.0], &[1])?;
    let peer = binary32(&[1.0], &[1, 1])?;

    // When: SwiGLU backward validates input ranks.
    let observed = swiglu_backward(
        &up_projection.view()?,
        &peer.view()?,
        &peer.view()?,
        EducationalExecutionProfile::Binary32Diagnostic,
    );

    // Then: rank remains distinct from dimension mismatch.
    assert!(matches!(observed, Err(OperatorError::RankMismatch)));
    Ok(())
}

#[test]
fn should_reject_dimension_mismatch_before_profile_when_both_are_invalid()
-> Result<(), Box<dyn Error>> {
    // Given: binary32 storage, a mismatched result-gradient shape, and the bf16 profile.
    let up_projection = binary32(&[1.0], &[1, 1])?;
    let gate_projection = binary32(&[1.0], &[1, 1])?;
    let result_gradient = binary32(&[1.0, 2.0], &[1, 2])?;

    // When: SwiGLU backward validates the compound-invalid request.
    let observed = swiglu_backward(
        &up_projection.view()?,
        &gate_projection.view()?,
        &result_gradient.view()?,
        EducationalExecutionProfile::BFloat16Conformance,
    );

    // Then: complete shape validation has stable precedence over profile authentication.
    assert!(matches!(observed, Err(OperatorError::DimensionMismatch)));
    Ok(())
}
