//! Owned reset-material values and complete provider-result authentication.

use kamerton_configuration::{GraphParameterRole, ParameterShapeDescriptor, ParameterShapePlan};
use kamerton_contracts::v1::{
    OptimizerResetMaterialRequest, OptimizerResetMaterialResult, OptimizerResetSelection,
    OptimizerResetSliceMaterial, OptimizerResetTensorAxis,
    authenticate_optimizer_reset_material_result, decode_optimizer_reset_tensor_material,
};

use super::ResetFailureKind;
use crate::reset_contract::neuron_reset_prng_identity;

/// Decoded parameter-aligned weight slices for one authenticated reset coordinate.
pub struct AuthenticatedResetSlice {
    /// Authenticated coordinate and cohort selection for this slice.
    pub selection: OptimizerResetSelection,
    /// Canonical up-projection weight tensor name.
    pub up_projection_name: String,
    /// Replacement up-projection row values indexed by model dimension.
    pub up_projection_row: Vec<f32>,
    /// Canonical gate-projection weight tensor name.
    pub gate_projection_name: String,
    /// Replacement gate-projection row values indexed by model dimension.
    pub gate_projection_row: Vec<f32>,
    /// Canonical down-projection weight tensor name.
    pub down_projection_name: String,
    /// Replacement down-projection column values indexed by model dimension.
    pub down_projection_column: Vec<f32>,
}

/// Authenticates and decodes one complete provider response against `plan`.
///
/// # Errors
///
/// Refuses an authority mismatch, invalid selection, nonfinite tensor payload, or allocation failure.
pub fn authenticate_material(
    plan: &ParameterShapePlan,
    request: &OptimizerResetMaterialRequest,
    result: OptimizerResetMaterialResult,
) -> Result<Vec<AuthenticatedResetSlice>, ResetFailureKind> {
    let neuron_reset_prng_id =
        neuron_reset_prng_identity().map_err(ResetFailureKind::InvalidAuthority)?;
    let materials =
        authenticate_optimizer_reset_material_result(request, result, neuron_reset_prng_id)?;
    let mut decoded = Vec::new();
    decoded
        .try_reserve_exact(materials.len())
        .map_err(|_| ResetFailureKind::AllocationFailed)?;
    for (expected, material) in request.selections().iter().zip(materials) {
        decoded.push(decode_slice(plan, expected, material)?);
    }
    Ok(decoded)
}

fn decode_slice(
    plan: &ParameterShapePlan,
    expected: &OptimizerResetSelection,
    material: OptimizerResetSliceMaterial,
) -> Result<AuthenticatedResetSlice, ResetFailureKind> {
    let (selection, up_material, gate_material, down_material) = material.into_parts();
    if selection != *expected {
        return Err(ResetFailureKind::InvalidMaterial("selection echo"));
    }
    let coordinate = expected.coordinate();
    let [up, gate, down] = block_weight_descriptors(plan, coordinate.block_number())?;
    let intermediate = coordinate.intermediate_index();
    Ok(AuthenticatedResetSlice {
        selection: expected.clone(),
        up_projection_name: up.canonical_name().to_owned(),
        up_projection_row: decode_optimizer_reset_tensor_material(
            up_material,
            up.canonical_name(),
            OptimizerResetTensorAxis::Row,
            intermediate,
            up.shape().dimensions()[1],
        )?,
        gate_projection_name: gate.canonical_name().to_owned(),
        gate_projection_row: decode_optimizer_reset_tensor_material(
            gate_material,
            gate.canonical_name(),
            OptimizerResetTensorAxis::Row,
            intermediate,
            gate.shape().dimensions()[1],
        )?,
        down_projection_name: down.canonical_name().to_owned(),
        down_projection_column: decode_optimizer_reset_tensor_material(
            down_material,
            down.canonical_name(),
            OptimizerResetTensorAxis::Column,
            intermediate,
            down.shape().dimensions()[0],
        )?,
    })
}

fn block_weight_descriptors(
    plan: &ParameterShapePlan,
    block_number: u64,
) -> Result<[ParameterShapeDescriptor; 3], ResetFailureKind> {
    let first = block_number
        .checked_mul(4)
        .and_then(|value| value.checked_add(2))
        .ok_or(ResetFailureKind::ExtentUnrepresentable)?;
    let _last = first
        .checked_add(2)
        .ok_or(ResetFailureKind::ExtentUnrepresentable)?;
    let descriptors = [
        plan.descriptor(first)?,
        plan.descriptor(first + 1)?,
        plan.descriptor(first + 2)?,
    ];
    let expected = [
        GraphParameterRole::BlockUpProjectionWeight,
        GraphParameterRole::BlockGateProjectionWeight,
        GraphParameterRole::BlockDownProjectionWeight,
    ];
    if descriptors.iter().zip(expected).all(|(descriptor, role)| {
        descriptor.block_ordinal() == Some(block_number) && descriptor.graph_role() == role
    }) {
        Ok(descriptors)
    } else {
        Err(ResetFailureKind::InvalidSelection)
    }
}
