//! Mapping from authenticated complete reset slices to canonical parameter elements.

use kamerton_configuration::{GraphParameterRole, ParameterShapeDescriptor};

use super::ResetFailureKind;
use super::material::AuthenticatedResetSlice;

/// Host-authenticated replacement mask and values for one canonical parameter.
pub struct ResetParameterMaterial {
    /// Elementwise binary selection mask (`1` where replaced, `0` where preserved).
    pub mask: Vec<u8>,
    /// Elementwise replacement value (`0.0` where preserved).
    pub values: Vec<f32>,
}

/// Builds the dense replacement mask and value payload for `descriptor` across `slices`.
///
/// # Errors
///
/// Refuses unrepresentable element counts or allocation failures.
pub fn parameter_material(
    descriptor: &ParameterShapeDescriptor,
    slices: &[AuthenticatedResetSlice],
) -> Result<ResetParameterMaterial, ResetFailureKind> {
    let count = usize::try_from(descriptor.shape().element_count())
        .map_err(|_| ResetFailureKind::ExtentUnrepresentable)?;
    let mut mask = Vec::new();
    let mut values = Vec::new();
    mask.try_reserve_exact(count)
        .map_err(|_| ResetFailureKind::AllocationFailed)?;
    values
        .try_reserve_exact(count)
        .map_err(|_| ResetFailureKind::AllocationFailed)?;
    for element in 0..descriptor.shape().element_count() {
        if let Some(value) = replacement_value(descriptor, element, slices) {
            mask.push(1);
            values.push(value);
        } else {
            mask.push(0);
            values.push(0.0);
        }
    }
    Ok(ResetParameterMaterial { mask, values })
}

/// Returns the authenticated replacement weight at `element` for `descriptor`, if any.
#[must_use]
pub fn replacement_value(
    descriptor: &ParameterShapeDescriptor,
    element: u64,
    slices: &[AuthenticatedResetSlice],
) -> Option<f32> {
    let dimensions = descriptor.shape().dimensions();
    let block_number = descriptor.block_ordinal()?;
    slices
        .iter()
        .filter(|slice| slice.selection.coordinate().block_number() == block_number)
        .find_map(|slice| replacement_for_slice(descriptor, dimensions, element, slice))
}

fn replacement_for_slice(
    descriptor: &ParameterShapeDescriptor,
    dimensions: &[u64],
    element: u64,
    slice: &AuthenticatedResetSlice,
) -> Option<f32> {
    let intermediate = slice.selection.coordinate().intermediate_index();
    let (values, coordinate_match, offset) = match descriptor.graph_role() {
        GraphParameterRole::BlockUpProjectionWeight => (
            &slice.up_projection_row,
            element / dimensions[1] == intermediate,
            element % dimensions[1],
        ),
        GraphParameterRole::BlockGateProjectionWeight => (
            &slice.gate_projection_row,
            element / dimensions[1] == intermediate,
            element % dimensions[1],
        ),
        GraphParameterRole::BlockDownProjectionWeight => (
            &slice.down_projection_column,
            element % dimensions[1] == intermediate,
            element / dimensions[1],
        ),
        _ => return None,
    };
    if !coordinate_match {
        return None;
    }
    usize::try_from(offset)
        .ok()
        .and_then(|index| values.get(index))
        .copied()
}
