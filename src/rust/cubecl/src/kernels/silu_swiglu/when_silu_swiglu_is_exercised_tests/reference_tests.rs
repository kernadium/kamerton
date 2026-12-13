//! CPU LLVM route executed-form KAT for CubeCL SiLU/SwiGLU; not independent conformance.

use super::super::{SiluSwiGluResult, TensorShape};
use crate::graph_support::assert_bits;

#[derive(Clone, Copy)]
pub(super) struct SiluSwiGluReferenceCase<'case> {
    pub(super) case_id: &'static str,
    pub(super) dimensions: [u64; 2],
    pub(super) up_projection: &'case [f32],
    pub(super) gate_projection: &'case [f32],
    pub(super) result_gradient: &'case [f32],
}

pub(super) struct SiluSwiGluReferenceResult {
    silu_gate: Vec<f32>,
    gated_activation: Vec<f32>,
    up_projection_gradient: Vec<f32>,
    silu_gate_gradient: Vec<f32>,
    gate_projection_gradient: Vec<f32>,
}

pub(super) fn scalar_reference(case: SiluSwiGluReferenceCase<'_>) -> SiluSwiGluReferenceResult {
    let mut result = SiluSwiGluReferenceResult {
        silu_gate: Vec::with_capacity(case.gate_projection.len()),
        gated_activation: Vec::with_capacity(case.gate_projection.len()),
        up_projection_gradient: Vec::with_capacity(case.gate_projection.len()),
        silu_gate_gradient: Vec::with_capacity(case.gate_projection.len()),
        gate_projection_gradient: Vec::with_capacity(case.gate_projection.len()),
    };
    for element_index in 0..case.gate_projection.len() {
        let up_projection = case.up_projection[element_index];
        let gate_projection = case.gate_projection[element_index];
        let result_gradient = case.result_gradient[element_index];
        let sigmoid_gate = kamerton_device_support::test_support::stable_sigmoid(gate_projection);
        let silu_gate = gate_projection * sigmoid_gate;
        let silu_gate_gradient = result_gradient * up_projection;
        // CPU LLVM execution exposed this InstCombine FMA placement. This KAT binds that
        // observed CPU executed form, not an independent reference or preregistered TOL.
        // HIP C++ contraction may differ and needs its own executed-route evidence.
        let silu_derivative =
            (gate_projection * sigmoid_gate).mul_add(1.0_f32 - sigmoid_gate, sigmoid_gate);
        result.silu_gate.push(silu_gate);
        result.gated_activation.push(up_projection * silu_gate);
        result
            .up_projection_gradient
            .push(result_gradient * silu_gate);
        result.silu_gate_gradient.push(silu_gate_gradient);
        result
            .gate_projection_gradient
            .push(silu_gate_gradient * silu_derivative);
    }
    result
}

pub(super) fn assert_reference(
    case: SiluSwiGluReferenceCase<'_>,
    shape: &TensorShape,
    observed: &SiluSwiGluResult,
    expected: &SiluSwiGluReferenceResult,
) {
    assert_bits(
        case.case_id,
        "silu_gate",
        observed.silu_gate(),
        &expected.silu_gate,
    );
    assert_bits(
        case.case_id,
        "gated_activation",
        observed.gated_activation(),
        &expected.gated_activation,
    );
    assert_bits(
        case.case_id,
        "up_projection_gradient",
        observed.up_projection_gradient(),
        &expected.up_projection_gradient,
    );
    assert_bits(
        case.case_id,
        "silu_gate_gradient",
        observed.silu_gate_gradient(),
        &expected.silu_gate_gradient,
    );
    assert_bits(
        case.case_id,
        "gate_projection_gradient",
        observed.gate_projection_gradient(),
        &expected.gate_projection_gradient,
    );
    assert!(!core::ptr::eq(observed.shape(), shape));
    assert_ne!(observed.silu_gate().as_ptr(), case.gate_projection.as_ptr());
    assert_ne!(
        observed.gated_activation().as_ptr(),
        case.up_projection.as_ptr()
    );
    assert_ne!(
        observed.up_projection_gradient().as_ptr(),
        case.result_gradient.as_ptr()
    );
    assert_ne!(
        observed.gate_projection_gradient().as_ptr(),
        case.gate_projection.as_ptr()
    );
}
