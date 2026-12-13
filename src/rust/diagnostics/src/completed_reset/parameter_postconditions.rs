//! Exact selected-material and untouched-parameter postconditions.

use crate::DiagnosticError;
use kamerton_configuration::{GraphParameterRole, ParameterShapeDescriptor, ParameterShapePlan};

use super::primitives::{dimension, failure, selected_elements};
use super::validation::CompletedResetValidationContext;
use super::{
    CompletedResetBinary32Payload, CompletedResetEventSliceSnapshot, CompletedResetMaterialSlice,
    CompletedResetValidationRule,
};

pub(super) fn require(
    context: &CompletedResetValidationContext<'_>,
    parameter_plan: &ParameterShapePlan,
    material: &[CompletedResetMaterialSlice],
) -> Result<(), DiagnosticError> {
    require_untouched_elements(context, parameter_plan)?;
    for (slice, replayed) in context.reset_event.selected_slices().iter().zip(material) {
        require_slice(
            context,
            parameter_plan,
            slice,
            GraphParameterRole::BlockUpProjectionWeight,
            replayed.up_projection_row(),
        )?;
        require_slice(
            context,
            parameter_plan,
            slice,
            GraphParameterRole::BlockGateProjectionWeight,
            replayed.gate_projection_row(),
        )?;
        require_slice(
            context,
            parameter_plan,
            slice,
            GraphParameterRole::BlockDownProjectionWeight,
            replayed.down_projection_column(),
        )?;
    }
    Ok(())
}

fn require_untouched_elements(
    context: &CompletedResetValidationContext<'_>,
    parameter_plan: &ParameterShapePlan,
) -> Result<(), DiagnosticError> {
    for parameter_index in 0..parameter_plan.parameter_count() {
        let descriptor = parameter_plan.descriptor(parameter_index)?;
        let index = usize::try_from(parameter_index)
            .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
        let before = context.before.parameters()[index].parameter().bits();
        let after = context.after.parameters()[index].parameter().bits();
        let selected = selected_elements(&descriptor, context.reset_event.selected_slices())?;
        let invalid = selected.iter().zip(before).zip(after).any(
            |((is_selected, before_value), after_value)| {
                !is_selected && before_value != after_value
            },
        );
        if invalid {
            return Err(failure(CompletedResetValidationRule::UntouchedParameter));
        }
    }
    Ok(())
}

fn require_slice(
    context: &CompletedResetValidationContext<'_>,
    parameter_plan: &ParameterShapePlan,
    slice: &CompletedResetEventSliceSnapshot,
    role: GraphParameterRole,
    expected: &CompletedResetBinary32Payload,
) -> Result<(), DiagnosticError> {
    let parameter_index = find_parameter(parameter_plan, role, slice.block_number())?;
    let descriptor = parameter_plan.descriptor(parameter_index as u64)?;
    let actual = context.after.parameters()[parameter_index]
        .parameter()
        .bits();
    let selected = select_slice(&descriptor, actual, slice.intermediate_index(), role)?;
    if selected != expected.bits() {
        return Err(failure(
            CompletedResetValidationRule::SelectedParameterMaterial,
        ));
    }
    Ok(())
}

fn find_parameter(
    parameter_plan: &ParameterShapePlan,
    role: GraphParameterRole,
    block_number: u64,
) -> Result<usize, DiagnosticError> {
    for parameter_index in 0..parameter_plan.parameter_count() {
        let descriptor = parameter_plan.descriptor(parameter_index)?;
        if descriptor.graph_role() == role && descriptor.block_ordinal() == Some(block_number) {
            return usize::try_from(parameter_index)
                .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication));
        }
    }
    Err(failure(
        CompletedResetValidationRule::SelectedParameterMaterial,
    ))
}

fn select_slice(
    descriptor: &ParameterShapeDescriptor,
    values: &[u32],
    intermediate_index: u64,
    role: GraphParameterRole,
) -> Result<Vec<u32>, DiagnosticError> {
    if matches!(
        role,
        GraphParameterRole::BlockUpProjectionWeight | GraphParameterRole::BlockGateProjectionWeight
    ) {
        return select_row(descriptor, values, intermediate_index);
    }
    select_column(descriptor, values, intermediate_index)
}

fn select_row(
    descriptor: &ParameterShapeDescriptor,
    values: &[u32],
    row: u64,
) -> Result<Vec<u32>, DiagnosticError> {
    let width = dimension(descriptor, 1)?;
    let start = usize::try_from(row)
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?
        .checked_mul(width)
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))?;
    let end = start
        .checked_add(width)
        .ok_or_else(|| failure(CompletedResetValidationRule::InputAuthentication))?;
    values
        .get(start..end)
        .map(<[u32]>::to_vec)
        .ok_or_else(|| failure(CompletedResetValidationRule::EventSliceInventory))
}

fn select_column(
    descriptor: &ParameterShapeDescriptor,
    values: &[u32],
    column: u64,
) -> Result<Vec<u32>, DiagnosticError> {
    let rows = dimension(descriptor, 0)?;
    let columns = dimension(descriptor, 1)?;
    let column = usize::try_from(column)
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    if column >= columns {
        return Err(failure(CompletedResetValidationRule::EventSliceInventory));
    }
    Ok((0..rows)
        .map(|row| values[row * columns + column])
        .collect())
}
