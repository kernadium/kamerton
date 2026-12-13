//! Read-only diagnostic inspection over authenticated engine and optimizer snapshots.

mod completed_reset;
mod error;
mod evaluation;
mod field;
mod identity;
mod inspection;
mod layer_formulas;
mod neuron_formulas;
mod reductions;
mod registry;
mod reset_plan;
mod snapshot;
mod update_hypothesis;
mod weight_block_formulas;

#[cfg(test)]
mod completed_reset_test_support;
#[cfg(test)]
mod diagnostic_test_support;
#[cfg(test)]
mod when_completed_reset_authentication_is_checked_tests;
#[cfg(test)]
mod when_completed_reset_event_is_authenticated_tests;
#[cfg(test)]
mod when_completed_reset_postconditions_are_checked_tests;
#[cfg(test)]
mod when_diagnostic_errors_are_reported_tests;
#[cfg(test)]
mod when_diagnostic_formulas_are_evaluated_tests;
#[cfg(test)]
mod when_diagnostic_inspection_is_authenticated_tests;
#[cfg(test)]
mod when_reset_plan_is_proposed_tests;

pub use completed_reset::{
    CompletedResetBinary32Payload, CompletedResetBytePayload, CompletedResetCohortSnapshot,
    CompletedResetEventFields, CompletedResetEventSliceSnapshot, CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot, CompletedResetLedgerSnapshot, CompletedResetMaterialReplay,
    CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice, CompletedResetMomentKind,
    CompletedResetMomentSnapshot, CompletedResetParameterSnapshot, CompletedResetQ8Replay,
    CompletedResetQ8ReplayRequest, CompletedResetSnapshotSource, CompletedResetStateFields,
    CompletedResetStateSnapshot, CompletedResetValidation, CompletedResetValidationRequest,
    CompletedResetValidationRule,
};
pub use error::DiagnosticError;
pub use field::{
    DiagnosticComponentDefinition, DiagnosticEvidenceDisposition, DiagnosticFieldDefinition,
    DiagnosticLevel, DiagnosticNumericKind, DiagnosticProvenance, DiagnosticProvenanceClass,
    DiagnosticRawNumbers, DiagnosticRawValue, DiagnosticSubjectId, DiagnosticUnavailableReason,
    DiagnosticUnavailableReasonCode,
};
pub use inspection::{DiagnosticInspection, DiagnosticInspectionRequest, DiagnosticMetric};
pub use registry::{DIAGNOSTIC_FIELD_CONTRACT_ID, diagnostic_fields};
pub use reset_plan::{
    DiagnosticNeuronCoordinate, DiagnosticResetPlan, DiagnosticResetPlanRequest,
    DiagnosticResetPolicy,
};
pub use snapshot::{
    CapturedDiagnosticOptimizerSnapshot, DiagnosticLayerSignal, DiagnosticNeuronSignal,
    DiagnosticNumericMatrix, DiagnosticNumericSeries, DiagnosticOptimizerIdentity,
    DiagnosticOptimizerParameterSnapshot, DiagnosticSnapshotIdentity,
    MATRIX_VALUES_SERIES_IDENTITY, ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot,
};

/// Inspects immutable, authenticated snapshots without exposing or mutating their owners.
///
/// # Errors
///
/// Returns [`DiagnosticError`] when snapshot identities, generations, variants, shapes, extents,
/// finite-value constraints, or the closed diagnostic registry cannot be authenticated.
pub fn inspect(
    request: DiagnosticInspectionRequest<'_>,
) -> Result<DiagnosticInspection, DiagnosticError> {
    inspection::inspect(request)
}

/// Produces an immutable advisory reset plan without consuming PRNG state or mutating engine state.
///
/// # Errors
///
/// Returns [`DiagnosticError`] when the policy identity is unauthenticated, the policy refuses,
/// allocation fails, or a proposed coordinate is duplicated or absent from the inspection.
pub fn propose_reset_plan(
    request: DiagnosticResetPlanRequest<'_>,
) -> Result<DiagnosticResetPlan, DiagnosticError> {
    reset_plan::propose_reset_plan(request)
}

/// Proves one completed reset against authenticated snapshots, event bytes, and independent
/// deterministic replay without mutating any supplied state.
///
/// # Errors
///
/// Returns [`DiagnosticError::CompletedResetValidation`] identifying the first failed closed
/// validation rule, or input authentication when a dependency returns an untyped refusal.
pub fn validate_completed_reset(
    request: CompletedResetValidationRequest<'_>,
) -> Result<CompletedResetValidation, DiagnosticError> {
    completed_reset::validate_completed_reset(request)
}

#[cfg(any(test, feature = "test-support"))]
pub mod inspection_test_support;

#[cfg(test)]
mod test_support;
