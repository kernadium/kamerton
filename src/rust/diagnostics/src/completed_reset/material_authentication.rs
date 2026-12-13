//! Independent PRNG-001 reset-material replay authentication.

use crate::DiagnosticError;

use super::primitives::{failure, require_binary32_payload};
use super::validation::CompletedResetValidationContext;
use super::{
    CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice, CompletedResetValidationRule,
};

pub(super) fn authenticate(
    context: &CompletedResetValidationContext<'_>,
) -> Result<Vec<CompletedResetMaterialSlice>, DiagnosticError> {
    let event_fields = context.reset_event.fields();
    let request = CompletedResetMaterialReplayRequest {
        configuration_sha256: context.configuration.configuration_sha256(),
        current_parameter_generation_id: &context.before.fields().parameter_generation_id,
        parameter_seed: &event_fields.parameter_seed,
        initialization_identity_sha256: &event_fields.initialization_identity_sha256,
        selected_slices: context.reset_event.selected_slices(),
    };
    let replayed = context
        .material_replay
        .replay(request)?
        .ok_or_else(|| failure(CompletedResetValidationRule::MaterialReplay))?;
    if replayed.len() != context.reset_event.selected_slices().len() {
        return Err(failure(CompletedResetValidationRule::MaterialReplay));
    }
    for (expected, actual) in context.reset_event.selected_slices().iter().zip(&replayed) {
        require_binding(expected, actual)?;
        require_binary32_payload(
            actual.up_projection_row(),
            actual.up_projection_row().bits().len(),
            CompletedResetValidationRule::MaterialReplay,
        )?;
        require_binary32_payload(
            actual.gate_projection_row(),
            actual.gate_projection_row().bits().len(),
            CompletedResetValidationRule::MaterialReplay,
        )?;
        require_binary32_payload(
            actual.down_projection_column(),
            actual.down_projection_column().bits().len(),
            CompletedResetValidationRule::MaterialReplay,
        )?;
    }
    Ok(replayed)
}

fn require_binding(
    expected: &super::CompletedResetEventSliceSnapshot,
    actual: &CompletedResetMaterialSlice,
) -> Result<(), DiagnosticError> {
    let valid = actual.selection() == expected
        && actual.up_projection_event_sha256() == expected.up_projection_row_sha256()
        && actual.gate_projection_event_sha256() == expected.gate_projection_row_sha256()
        && actual.down_projection_event_sha256() == expected.down_projection_column_sha256();
    if !valid {
        return Err(failure(CompletedResetValidationRule::MaterialReplay));
    }
    Ok(())
}
