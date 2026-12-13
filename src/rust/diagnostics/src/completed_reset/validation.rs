//! Ordered orchestration of every completed-reset proof stage.

use crate::{DiagnosticError, DiagnosticResetPlan};
use kamerton_configuration::{AdmittedConfiguration, InitializationRecord, ParameterShapePlan};

use super::primitives::failure;
use super::{
    CompletedResetEventSnapshot, CompletedResetMaterialReplay, CompletedResetQ8Replay,
    CompletedResetSnapshotSource, CompletedResetStateSnapshot, CompletedResetValidationRule,
    cohort_postconditions, event_authentication, material_authentication, optimizer_postconditions,
    parameter_postconditions, snapshot_authentication,
};

/// Borrowed dependencies for one read-only completed-reset proof.
pub struct CompletedResetValidationRequest<'input> {
    /// Complete current operation configuration.
    pub configuration: &'input AdmittedConfiguration,
    /// Ordinary source initialization lineage.
    pub initialization_record: &'input InitializationRecord,
    /// Authenticated advisory reset selection.
    pub reset_plan: &'input DiagnosticResetPlan,
    /// Expected exact action identity.
    pub expected_action_identity_sha256: &'input str,
    /// Authenticated state before the reset.
    pub before: &'input dyn CompletedResetSnapshotSource,
    /// Authenticated state after the reset.
    pub after: &'input dyn CompletedResetSnapshotSource,
    /// Independent deterministic material replay.
    pub material_replay: &'input dyn CompletedResetMaterialReplay,
    /// Independent q8 replay for touched blocks.
    pub q8_replay: &'input dyn CompletedResetQ8Replay,
}

/// Positive receipt emitted only after every exact postcondition succeeds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CompletedResetValidation {
    pre_parameter_generation_id: String,
    post_parameter_generation_id: String,
    reset_event_sha256: String,
    validated_selection_count: usize,
}

impl CompletedResetValidation {
    /// Returns the authenticated pre-reset parameter generation.
    #[must_use]
    pub fn pre_parameter_generation_id(&self) -> &str {
        &self.pre_parameter_generation_id
    }

    /// Returns the authenticated post-reset parameter generation.
    #[must_use]
    pub fn post_parameter_generation_id(&self) -> &str {
        &self.post_parameter_generation_id
    }

    /// Returns the authenticated canonical reset-event digest.
    #[must_use]
    pub fn reset_event_sha256(&self) -> &str {
        &self.reset_event_sha256
    }

    /// Returns the number of fully validated selected cohorts.
    #[must_use]
    pub const fn validated_selection_count(&self) -> usize {
        self.validated_selection_count
    }
}

pub(super) struct CompletedResetValidationContext<'input> {
    pub(super) configuration: &'input AdmittedConfiguration,
    pub(super) initialization_record: &'input InitializationRecord,
    pub(super) reset_plan: &'input DiagnosticResetPlan,
    pub(super) before: &'input CompletedResetStateSnapshot,
    pub(super) after: &'input CompletedResetStateSnapshot,
    pub(super) reset_event: &'input CompletedResetEventSnapshot,
    pub(super) expected_action_identity_sha256: &'input str,
    pub(super) material_replay: &'input dyn CompletedResetMaterialReplay,
    pub(super) q8_replay: &'input dyn CompletedResetQ8Replay,
}

pub(crate) fn validate_completed_reset(
    request: CompletedResetValidationRequest<'_>,
) -> Result<CompletedResetValidation, DiagnosticError> {
    validate_core(request).map_err(|error| match error {
        DiagnosticError::CompletedResetValidation(_) => error,
        _ => failure(CompletedResetValidationRule::InputAuthentication),
    })
}

fn validate_core(
    request: CompletedResetValidationRequest<'_>,
) -> Result<CompletedResetValidation, DiagnosticError> {
    let parameter_plan = ParameterShapePlan::new(request.configuration.model_configuration());
    let before = request
        .before
        .capture_authenticated()?
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotAuthority))?;
    let after = request
        .after
        .capture_authenticated()?
        .ok_or_else(|| failure(CompletedResetValidationRule::SnapshotAuthority))?;
    request
        .initialization_record
        .require_training_lineage(
            request.configuration.model_configuration(),
            before.ledger().initialization_identity_sha256(),
        )
        .map_err(|_| failure(CompletedResetValidationRule::InputAuthentication))?;
    let reset_event = after
        .last_reset_event()
        .ok_or_else(|| failure(CompletedResetValidationRule::EventGenerationBinding))?;
    snapshot_authentication::require_inventory(request.configuration, &parameter_plan, &before)?;
    snapshot_authentication::require_inventory(request.configuration, &parameter_plan, &after)?;
    let context = CompletedResetValidationContext {
        configuration: request.configuration,
        initialization_record: request.initialization_record,
        reset_plan: request.reset_plan,
        before: &before,
        after: &after,
        reset_event,
        expected_action_identity_sha256: request.expected_action_identity_sha256,
        material_replay: request.material_replay,
        q8_replay: request.q8_replay,
    };
    event_authentication::require_bindings(&context)?;
    let material = material_authentication::authenticate(&context)?;
    parameter_postconditions::require(&context, &parameter_plan, &material)?;
    optimizer_postconditions::require(&context, &parameter_plan)?;
    cohort_postconditions::require(&context)?;
    Ok(CompletedResetValidation {
        pre_parameter_generation_id: before.fields().parameter_generation_id.clone(),
        post_parameter_generation_id: after.fields().parameter_generation_id.clone(),
        reset_event_sha256: reset_event.canonical_payload().sha256().to_owned(),
        validated_selection_count: context.reset_plan.selections().len(),
    })
}
