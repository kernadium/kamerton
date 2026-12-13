//! Shared synthetic resident-reset test helpers for Burn and CubeCL unit tests.

use std::error::Error;

use kamerton_configuration::{GraphParameterRole, ParameterShapeDescriptor, ParameterShapePlan};
use kamerton_contracts::v1::{
    OptimizerResetEventSlice, OptimizerResetMaterialRequest, OptimizerResetMaterialResult,
    OptimizerResetSelection, OptimizerResetSliceMaterial, OptimizerResetTensorAxis,
    OptimizerResetTensorMaterial,
};
use kamerton_cryptography::sha256_hex;

/// Fault injection selector for synthetic reset-material slices in Burn and CubeCL tests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ResetSliceFault {
    /// Emit valid finite slices with matching SHA-256 digests.
    None,
    /// Emit an intentionally mismatched SHA-256 digest on the up-projection slice.
    WrongUpDigest,
    /// Emit a nonfinite value on every element of the up-projection slice.
    NonfiniteUp(f32),
}

/// Computes the expected replacement weight value at `element` for one parameter `descriptor`
/// under `slices`, or `Ok(None)` when `element` is unaffected by the reset.
///
/// # Errors
///
/// Propagates any error returned by `material_value`.
pub fn expected_reset_element_value(
    descriptor: &ParameterShapeDescriptor,
    element: u64,
    slices: &[OptimizerResetEventSlice],
    material_value: impl Fn(
        GraphParameterRole,
        &OptimizerResetSelection,
        u64,
    ) -> Result<f32, Box<dyn Error>>,
) -> Result<Option<f32>, Box<dyn Error>> {
    let Some(block_number) = descriptor.block_ordinal() else {
        return Ok(None);
    };
    let dimensions = descriptor.shape().dimensions();
    for event_slice in slices {
        let selection = event_slice.selection();
        if selection.coordinate().block_number() != block_number {
            continue;
        }
        let intermediate = selection.coordinate().intermediate_index();
        let axis_index = match descriptor.graph_role() {
            GraphParameterRole::BlockUpProjectionWeight
            | GraphParameterRole::BlockGateProjectionWeight
                if element / dimensions[1] == intermediate =>
            {
                Some(element % dimensions[1])
            }
            GraphParameterRole::BlockDownProjectionWeight
                if element % dimensions[1] == intermediate =>
            {
                Some(element / dimensions[1])
            }
            _ => None,
        };
        if let Some(axis_index) = axis_index {
            return Ok(Some(material_value(
                descriptor.graph_role(),
                selection,
                axis_index,
            )?));
        }
    }
    Ok(None)
}

/// Builds one synthetic [`OptimizerResetSliceMaterial`] for `selection` across up, gate, and down
/// projections, applying `fault` only to the up-projection tensor.
///
/// Returns `None` if a block descriptor is missing, an extent overflows, or `material_value` fails.
#[must_use]
pub fn build_reset_material_slice(
    plan: &ParameterShapePlan,
    selection: &OptimizerResetSelection,
    fault: ResetSliceFault,
    material_value: impl Fn(GraphParameterRole, &OptimizerResetSelection, u64) -> Option<f32>,
) -> Option<OptimizerResetSliceMaterial> {
    let block = selection.coordinate().block_number();
    let up =
        find_block_parameter_descriptor(plan, block, GraphParameterRole::BlockUpProjectionWeight)?;
    let gate = find_block_parameter_descriptor(
        plan,
        block,
        GraphParameterRole::BlockGateProjectionWeight,
    )?;
    let down = find_block_parameter_descriptor(
        plan,
        block,
        GraphParameterRole::BlockDownProjectionWeight,
    )?;
    Some(OptimizerResetSliceMaterial::new(
        selection.clone(),
        build_reset_tensor_material(
            &up,
            selection,
            OptimizerResetTensorAxis::Row,
            up.shape().dimensions()[1],
            fault,
            &material_value,
        )?,
        build_reset_tensor_material(
            &gate,
            selection,
            OptimizerResetTensorAxis::Row,
            gate.shape().dimensions()[1],
            ResetSliceFault::None,
            &material_value,
        )?,
        build_reset_tensor_material(
            &down,
            selection,
            OptimizerResetTensorAxis::Column,
            down.shape().dimensions()[0],
            ResetSliceFault::None,
            &material_value,
        )?,
    ))
}

/// Wraps synthesized reset slices in an authenticated [`OptimizerResetMaterialResult`] echoing
/// `request`'s seed and lineage authorities.
#[must_use]
pub fn build_reset_material_result(
    request: &OptimizerResetMaterialRequest,
    slices: Vec<OptimizerResetSliceMaterial>,
) -> OptimizerResetMaterialResult {
    OptimizerResetMaterialResult::new(
        request.clone(),
        "kamerton:reset-material-provider:1.0".to_owned(),
        request.parameter_seed_identity().to_owned(),
        "kamerton:prng:neuron-reset-weight-slices:1".to_owned(),
        request.initialization_lineage_identity_sha256().to_owned(),
        slices,
    )
}

/// Finds the parameter descriptor in `plan` matching `(block_number, role)`.
#[must_use]
pub fn find_block_parameter_descriptor(
    plan: &ParameterShapePlan,
    block_number: u64,
    role: GraphParameterRole,
) -> Option<ParameterShapeDescriptor> {
    for index in 0..plan.parameter_count() {
        let candidate = plan.descriptor(index).ok()?;
        if candidate.block_ordinal() == Some(block_number) && candidate.graph_role() == role {
            return Some(candidate);
        }
    }
    None
}

fn build_reset_tensor_material(
    descriptor: &ParameterShapeDescriptor,
    selection: &OptimizerResetSelection,
    axis: OptimizerResetTensorAxis,
    extent: u64,
    fault: ResetSliceFault,
    material_value: &impl Fn(GraphParameterRole, &OptimizerResetSelection, u64) -> Option<f32>,
) -> Option<OptimizerResetTensorMaterial> {
    let byte_count = usize::try_from(extent)
        .ok()
        .and_then(|count| count.checked_mul(size_of::<f32>()))?;
    let mut payload = Vec::new();
    payload.try_reserve_exact(byte_count).ok()?;
    for axis_index in 0..extent {
        let value = match fault {
            ResetSliceFault::NonfiniteUp(value) => value,
            _ => material_value(descriptor.graph_role(), selection, axis_index)?,
        };
        payload.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    let digest = if matches!(fault, ResetSliceFault::WrongUpDigest) {
        "ff".repeat(32)
    } else {
        sha256_hex(&payload)
    };
    Some(OptimizerResetTensorMaterial::new(
        descriptor.canonical_name().to_owned(),
        axis,
        selection.coordinate().intermediate_index(),
        extent,
        payload,
        digest,
    ))
}
