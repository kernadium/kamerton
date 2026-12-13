//! Focused host-boundary and CPU-runtime tests for CubeCL residual operators.

#[path = "when_residual_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{ResidualReferenceCase, assert_reference};

#[test]
fn should_borrow_host_buffers_when_residual_requests_are_constructed() -> Result<(), Box<dyn Error>>
{
    // Given: one shared shape and exact forward and backward host buffers.
    let shape = TensorShape::new(&[1, 2])?;
    let residual_stream = [1.0_f32, -2.0];
    let down_projection = [0.5_f32, 4.0];
    let result_gradient = [0.25_f32, -3.0];

    // When: both host-only residual requests are constructed.
    let forward = ResidualForwardHostRequest::new(&shape, &residual_stream, &down_projection)?;
    let backward = ResidualBackwardHostRequest::new(&shape, &result_gradient)?;

    // Then: every buffer and the shared shape remain borrowed without copying.
    assert!(core::ptr::eq(forward.shape(), &shape));
    assert!(core::ptr::eq(
        forward.residual_stream(),
        residual_stream.as_slice()
    ));
    assert!(core::ptr::eq(
        forward.down_projection(),
        down_projection.as_slice()
    ));
    assert!(core::ptr::eq(backward.shape(), &shape));
    assert!(core::ptr::eq(
        backward.result_gradient(),
        result_gradient.as_slice()
    ));
    Ok(())
}

#[test]
fn should_refuse_shape_when_residual_rank_is_not_two() -> Result<(), Box<dyn Error>> {
    // Given: a shared rank-one shape.
    let shape = TensorShape::new(&[2])?;

    // When: residual forward binds its rank-two host contract.
    let observed_forward = ResidualForwardHostRequest::new(&shape, &[1.0, 2.0], &[0.5, 0.5]);
    let observed_backward = ResidualBackwardHostRequest::new(&shape, &[1.0, 2.0]);

    // Then: the semantic source role and exact rank are reported.
    assert_eq!(
        observed_forward,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::ResidualStream,
            expected: 2,
            actual: 1,
        })
    );
    assert_eq!(
        observed_backward,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::ResultGradient,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_result_gradient_when_residual_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a two-element shared shape and one-element upstream derivative.
    let shape = TensorShape::new(&[1, 2])?;

    // When: residual backward validates its borrowed extent.
    let observed = ResidualBackwardHostRequest::new(&shape, &[1.0]);

    // Then: the gradient mismatch is rejected before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::ResultGradient,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_down_projection_when_residual_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a two-element shared shape and one-element block delta.
    let shape = TensorShape::new(&[1, 2])?;

    // When: residual forward validates both borrowed extents.
    let observed = ResidualForwardHostRequest::new(&shape, &[1.0, 2.0], &[0.5]);

    // Then: the block-delta mismatch is rejected before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::DownProjection,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_result_gradient_when_residual_seed_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: a shape-correct upstream derivative containing infinity.
    let shape = TensorShape::new(&[1, 2])?;

    // When: residual backward validates its host finite boundary.
    let observed = ResidualBackwardHostRequest::new(&shape, &[1.0, f32::INFINITY]);

    // Then: the exact role and index are rejected before CubeCL executes.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::ResultGradient,
            index: 1,
        })
    );
    Ok(())
}

#[test]
fn should_match_scalar_reference_when_multiple_residual_cases_execute() -> Result<(), Box<dyn Error>>
{
    // Given: two differently shaped fixtures with arbitrary signed upstream derivatives.
    let cases = [
        ResidualReferenceCase {
            case_id: "one_row_three_features",
            dimensions: [1, 3],
            residual_stream: &[1.0, -2.0, 3.0],
            down_projection: &[0.5, 4.0, -1.0],
            result_gradient: &[0.25, -3.0, 2.0],
        },
        ResidualReferenceCase {
            case_id: "two_rows_two_features",
            dimensions: [2, 2],
            residual_stream: &[0.0, -0.0, 8.0, -4.0],
            down_projection: &[-0.0, 0.0, -3.0, 1.5],
            result_gradient: &[-1.5, 0.25, 7.0, -2.0],
        },
    ];

    // When: CubeCL and an independent scalar reference evaluate each operator twice.
    for case in cases {
        let shape = TensorShape::new(&case.dimensions)?;
        let forward_request =
            ResidualForwardHostRequest::new(&shape, case.residual_stream, case.down_projection)?;
        let backward_request = ResidualBackwardHostRequest::new(&shape, case.result_gradient)?;
        let forward = execute_residual_forward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            forward_request,
        )?;
        let repeated_forward = execute_residual_forward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            forward_request,
        )?;
        let backward = execute_residual_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            backward_request,
        )?;
        let repeated_backward = execute_residual_backward_unattested(
            &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
            backward_request,
        )?;

        // Then: exact scalar bits, fresh ownership, and repeated results all agree.
        assert_eq!(forward, repeated_forward, "{}:forward repeat", case.case_id);
        assert_eq!(
            backward, repeated_backward,
            "{}:backward repeat",
            case.case_id
        );
        assert_reference(case, &shape, &forward, &backward);
    }
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_residual_sum_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: finite residual operands whose sum overflows binary32 storage.
    let shape = TensorShape::new(&[1, 1])?;
    let bad_request = ResidualForwardHostRequest::new(&shape, &[f32::MAX], &[f32::MAX])?;
    let bad = execute_residual_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        bad_request,
    );

    // When: an independent clean request executes after the rejected output.
    let clean_request = ResidualForwardHostRequest::new(&shape, &[2.0], &[3.0])?;
    let clean = execute_residual_forward_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        clean_request,
    )?;

    // Then: the bad sum is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::NextResidualStream,
            index: 0,
        })
    );
    assert_eq!(clean.next_residual_stream(), [5.0].as_slice());
    Ok(())
}
