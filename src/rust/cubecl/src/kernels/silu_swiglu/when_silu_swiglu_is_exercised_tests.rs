//! Focused host-boundary and CPU-runtime tests for the CubeCL SiLU/SwiGLU probe.

#[path = "when_silu_swiglu_is_exercised_tests/reference_tests.rs"]
mod reference_tests;
use reference_tests as reference;

use std::error::Error;

use super::*;
use reference::{SiluSwiGluReferenceCase, assert_reference, scalar_reference};

#[test]
fn should_borrow_host_buffers_when_silu_swiglu_request_is_constructed() -> Result<(), Box<dyn Error>>
{
    // Given: one shared shape and exact host buffers.
    let shape = TensorShape::new(&[1, 2])?;
    let up_projection = [2.0_f32, -1.0];
    let gate_projection = [0.0_f32, -0.0];
    let result_gradient = [0.5_f32, -2.0];

    // When: the host-only SiLU/SwiGLU request is constructed.
    let observed =
        SiluSwiGluHostRequest::new(&shape, &up_projection, &gate_projection, &result_gradient)?;

    // Then: every buffer and the shared shape remain borrowed without copying.
    assert!(core::ptr::eq(observed.shape(), &shape));
    assert!(core::ptr::eq(
        observed.up_projection(),
        up_projection.as_slice()
    ));
    assert!(core::ptr::eq(
        observed.gate_projection(),
        gate_projection.as_slice()
    ));
    assert!(core::ptr::eq(
        observed.result_gradient(),
        result_gradient.as_slice()
    ));
    Ok(())
}

#[test]
fn should_refuse_shape_when_silu_swiglu_rank_is_not_two() -> Result<(), Box<dyn Error>> {
    // Given: a shared rank-one shape.
    let shape = TensorShape::new(&[2])?;

    // When: the SiLU/SwiGLU probe binds its rank-two host contract.
    let observed = SiluSwiGluHostRequest::new(&shape, &[1.0, 2.0], &[0.0, 0.0], &[1.0, 1.0]);

    // Then: the semantic source role and exact rank are reported.
    assert_eq!(
        observed,
        Err(CubeClGraphError::InvalidRank {
            role: CubeClGraphTensorRole::UpProjection,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_gate_projection_when_silu_swiglu_extent_is_wrong() -> Result<(), Box<dyn Error>> {
    // Given: a two-element shared shape and one-element gate projection.
    let shape = TensorShape::new(&[1, 2])?;

    // When: the SiLU/SwiGLU probe validates every borrowed extent.
    let observed = SiluSwiGluHostRequest::new(&shape, &[1.0, 2.0], &[0.0], &[1.0, 1.0]);

    // Then: the gate-projection mismatch is rejected before upload.
    assert_eq!(
        observed,
        Err(CubeClGraphError::ElementCountMismatch {
            role: CubeClGraphTensorRole::GateProjection,
            expected: 2,
            actual: 1,
        })
    );
    Ok(())
}

#[test]
fn should_refuse_up_projection_when_silu_swiglu_value_is_nonfinite() -> Result<(), Box<dyn Error>> {
    // Given: a shape-correct request containing one NaN up-projection value.
    let shape = TensorShape::new(&[1, 1])?;

    // When: the SiLU/SwiGLU host finite boundary is validated.
    let observed = SiluSwiGluHostRequest::new(&shape, &[f32::NAN], &[0.0], &[1.0]);

    // Then: the exact role and index are rejected before CubeCL executes.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteHostInput {
            role: CubeClGraphTensorRole::UpProjection,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_attest_cpu_executed_form_when_multiple_silu_swiglu_cases_execute()
-> Result<(), Box<dyn Error>> {
    // Given: differently shaped fixtures spanning signed zero and both exponential branches.
    let cases = [
        SiluSwiGluReferenceCase {
            case_id: "signed_zero_gate",
            dimensions: [1, 3],
            up_projection: &[2.0, -1.0, 0.5],
            gate_projection: &[0.0, -0.0, 0.0],
            result_gradient: &[0.25, -2.0, 3.0],
        },
        SiluSwiGluReferenceCase {
            case_id: "two_rows_signed_gate",
            dimensions: [2, 2],
            up_projection: &[0.5, -0.5, 2.0, -1.0],
            gate_projection: &[1.0, -1.0, 2.0, -2.0],
            result_gradient: &[0.5, -1.5, 0.25, 2.0],
        },
    ];

    // When: the CPU LLVM route executes twice beside its observed fused scalar form.
    for case in cases {
        let shape = TensorShape::new(&case.dimensions)?;
        let request = SiluSwiGluHostRequest::new(
            &shape,
            case.up_projection,
            case.gate_projection,
            case.result_gradient,
        )?;
        let observed =
            execute_silu_swiglu_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request)?;
        let repeated =
            execute_silu_swiglu_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request)?;
        let expected = scalar_reference(case);

        // Then: CPU self-repeatability and this CPU executed-form KAT are exact, not HIP/TOL proof.
        assert_eq!(observed, repeated, "{}:repeat", case.case_id);
        assert_reference(case, &shape, &observed, &expected);
    }
    Ok(())
}

#[test]
fn should_reject_activation_when_swiglu_product_overflows() -> Result<(), Box<dyn Error>> {
    // Given: finite branches whose SwiGLU multiplication overflows.
    let shape = TensorShape::new(&[1, 1])?;
    let request = SiluSwiGluHostRequest::new(&shape, &[f32::MAX], &[2.0], &[1.0])?;

    // When: the gated activation is checked after the reloaded SiLU boundary.
    let observed =
        execute_silu_swiglu_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request);

    // Then: the nonfinite operation output is quarantined before backward.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::GatedActivation,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_reject_gate_gradient_when_composed_silu_derivative_overflows()
-> Result<(), Box<dyn Error>> {
    // Given: finite branch gradients whose subsequent SiLU derivative product overflows.
    let shape = TensorShape::new(&[1, 1])?;
    let request = SiluSwiGluHostRequest::new(&shape, &[1.7], &[2.0], &[1.9e38])?;

    // When: the checked SwiGLU derivative is reloaded into the SiLU backward launch.
    let observed =
        execute_silu_swiglu_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), request);

    // Then: the final nonfinite gate-projection gradient is quarantined.
    assert_eq!(
        observed,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::GateProjectionGradient,
            index: 0,
        })
    );
    Ok(())
}

#[test]
fn should_allow_clean_followup_when_swiglu_branch_gradient_is_nonfinite()
-> Result<(), Box<dyn Error>> {
    // Given: a zero forward whose finite up projection and seed overflow the SiLU-gate gradient.
    let shape = TensorShape::new(&[1, 1])?;
    let bad_request = SiluSwiGluHostRequest::new(&shape, &[f32::MAX], &[0.0], &[2.0])?;
    let bad =
        execute_silu_swiglu_unattested(&cubecl::Device::Cpu(cubecl::cpu::CpuDevice), bad_request);

    // When: an independent clean request executes after the rejected gradient.
    let clean_request = SiluSwiGluHostRequest::new(&shape, &[2.0], &[0.0], &[0.5])?;
    let clean = execute_silu_swiglu_unattested(
        &cubecl::Device::Cpu(cubecl::cpu::CpuDevice),
        clean_request,
    )?;

    // Then: the bad derivative is quarantined and no state contaminates the clean result.
    assert_eq!(
        bad,
        Err(CubeClGraphError::NonFiniteMaterialized {
            stage: CubeClGraphStage::SiluGateGradient,
            index: 0,
        })
    );
    assert_eq!(clean.gated_activation(), [0.0].as_slice());
    assert_eq!(clean.up_projection_gradient(), [0.0].as_slice());
    Ok(())
}
