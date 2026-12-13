//! rust_educational facade over the existing backend-free Rust-family diagnostics leaf.

pub use kamerton_diagnostics::{
    CompletedResetBinary32Payload, CompletedResetBytePayload, CompletedResetCohortSnapshot,
    CompletedResetEventFields, CompletedResetEventSliceSnapshot, CompletedResetEventSnapshot,
    CompletedResetLedgerEntrySnapshot, CompletedResetLedgerSnapshot, CompletedResetMaterialReplay,
    CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice, CompletedResetMomentKind,
    CompletedResetMomentSnapshot, CompletedResetParameterSnapshot, CompletedResetQ8Replay,
    CompletedResetQ8ReplayRequest, CompletedResetSnapshotSource, CompletedResetStateFields,
    CompletedResetStateSnapshot, CompletedResetValidation, CompletedResetValidationRequest,
    CompletedResetValidationRule, DIAGNOSTIC_FIELD_CONTRACT_ID, DiagnosticComponentDefinition,
    DiagnosticError, DiagnosticEvidenceDisposition, DiagnosticFieldDefinition,
    DiagnosticInspection, DiagnosticInspectionRequest, DiagnosticLayerSignal, DiagnosticLevel,
    DiagnosticMetric, DiagnosticNeuronCoordinate, DiagnosticNeuronSignal, DiagnosticNumericKind,
    DiagnosticNumericMatrix, DiagnosticNumericSeries, DiagnosticOptimizerParameterSnapshot,
    DiagnosticProvenance, DiagnosticProvenanceClass, DiagnosticRawNumbers, DiagnosticRawValue,
    DiagnosticResetPlan, DiagnosticResetPlanRequest, DiagnosticResetPolicy, DiagnosticSubjectId,
    DiagnosticUnavailableReason, DiagnosticUnavailableReasonCode, ReadOnlyDiagnosticEngineSnapshot,
    ReadOnlyDiagnosticOptimizerSnapshot, diagnostic_fields, inspect, propose_reset_plan,
    validate_completed_reset,
};
