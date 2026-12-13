//! Behavior tests for the stable diagnostic refusal surface.

use std::error::Error as _;

use super::DiagnosticError;

#[test]
fn should_preserve_stable_message_when_diagnostic_inspection_is_refused() {
    // Given: every leaf diagnostic refusal with a stable public message.
    let cases = [
        (
            DiagnosticError::InvalidIdentity("configuration"),
            "configuration identity must be lowercase SHA-256",
        ),
        (
            DiagnosticError::InvalidNumericSeries,
            "diagnostic snapshot series must be nonempty and finite",
        ),
        (
            DiagnosticError::InvalidNumericMatrix,
            "diagnostic matrix values must match positive row-major extents",
        ),
        (
            DiagnosticError::InvalidOptimizerParameterSnapshot,
            "diagnostic optimizer evidence has invalid extents or values",
        ),
        (
            DiagnosticError::EngineConfigurationMismatch,
            "diagnostic engine snapshot belongs to another configuration",
        ),
        (
            DiagnosticError::OptimizerEvidenceRequiresTraining,
            "diagnostic optimizer evidence requires a training configuration",
        ),
        (
            DiagnosticError::SnapshotBindingMismatch,
            "diagnostic snapshots do not share one configuration, generation, and variant",
        ),
        (
            DiagnosticError::SubjectRosterOverflow,
            "diagnostic subject roster exceeds its finite implementation bound",
        ),
        (
            DiagnosticError::SnapshotShapeMismatch("parameter"),
            "diagnostic parameter shape disagrees with configuration",
        ),
        (
            DiagnosticError::ParameterExtentMismatch,
            "diagnostic parameter evidence disagrees with its graph shape",
        ),
        (
            DiagnosticError::InvalidQ8Codebook,
            "diagnostic q8 codebook must contain one value per byte code",
        ),
        (
            DiagnosticError::InvalidBiasCorrection,
            "diagnostic optimizer inputs cannot form a next bias correction",
        ),
        (
            DiagnosticError::AllocationFailed,
            "diagnostic allocation could not be reserved",
        ),
        (
            DiagnosticError::ResetSelectionCountExceeded,
            "diagnostic reset policy selected more members than were inspected",
        ),
        (
            DiagnosticError::InvalidResetSelection,
            "diagnostic reset selections must be unique inspected neuron coordinates",
        ),
        (
            DiagnosticError::InternalContract("fixture"),
            "diagnostic closed contract failed: fixture",
        ),
    ];

    // When: each refusal is rendered through its public Error implementation.
    let observed = cases.map(|(error, _)| (error.to_string(), error.source().is_none()));

    // Then: messages remain exact and leaf refusals do not invent causal errors.
    let expected = cases.map(|(_, message)| (message.to_owned(), true));
    assert_eq!(observed, expected);
}
