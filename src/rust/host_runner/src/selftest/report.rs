//! Shared selftest row-closure validation, report composition, and prepared publication.

use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactContentObservation, EngineReport, EngineRequest,
    ExecutionConfiguration, ProtocolJsonValue, SelftestNumericalProvider, SelftestReportRow,
    compose_selftest_report,
};
use kamerton_runner_support::ProcessFailure;

use crate::report_value::{field, text};

/// One bound selftest fixture row ready for closure validation and report composition.
pub struct SelftestBoundRow<'a> {
    /// Declared roster row object.
    pub declaration: &'a ProtocolJsonValue,
    /// Actual bound output byte observations in declared order.
    pub outputs: &'a [ArtifactContentObservation],
    /// Tolerance artifact identities for numerical rows (empty for exact-byte rows).
    pub tolerances: &'a [ArtifactContentIdentity],
    /// Whether this row requires numerical evidence from a provider rather than exact byte match.
    pub is_numerical: bool,
}

/// Returns the expected `(output_count, tolerance_count)` for one selftest declaration `purpose`.
#[must_use]
pub fn expected_row_counts(purpose: &str) -> (usize, usize) {
    match purpose {
        "graph_case1a_forward_backward" => (2, 2),
        "optimizer_apply_kat" => (16, 8),
        _ => (1, 0),
    }
}

/// Validates that one bound selftest row matches its declaration, expected output/tolerance
/// cardinality, and non-empty observed byte invariant.
///
/// # Errors
/// Returns a static diagnostic reason if the declaration, cardinality, or bytes disagree.
pub fn verify_row_closure(
    row_declaration: &ProtocolJsonValue,
    expected_declaration: &ProtocolJsonValue,
    outputs: &[ArtifactContentObservation],
    tolerances: &[ArtifactContentIdentity],
) -> Result<(usize, usize), &'static str> {
    let purpose = field(expected_declaration, "purpose")
        .and_then(text)
        .map_err(|_| "selftest declaration purpose absent")?;
    let (expected_outputs, expected_tolerances) = expected_row_counts(purpose);
    if row_declaration != expected_declaration
        || outputs.len() != expected_outputs
        || tolerances.len() != expected_tolerances
        || outputs.iter().any(|output| output.bytes().is_empty())
    {
        return Err("bound selftest row closure differs");
    }
    Ok((expected_outputs, expected_tolerances))
}

/// Composes one canonical `EngineReport` from bound selftest rows and a numerical provider.
///
/// # Errors
/// Returns the provider or contract report-composition error string.
pub fn compose_bound_selftest_report(
    request: &EngineRequest,
    request_sha256: &str,
    execution: &ExecutionConfiguration,
    roster: &[u8],
    rows: &[SelftestBoundRow<'_>],
    provider: &mut SelftestNumericalProvider<'_>,
) -> Result<EngineReport, String> {
    let report_rows = rows
        .iter()
        .map(|row| {
            Ok(SelftestReportRow {
                declaration: row.declaration,
                outputs: row.outputs,
                numerical_evidence: if row.is_numerical {
                    provider(row.declaration, row.outputs, row.tolerances)?
                } else {
                    Vec::new()
                },
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    compose_selftest_report(request, request_sha256, execution, roster, report_rows)
}

/// Executes prepared selftest report composition and publication with engine-owned callbacks.
///
/// # Errors
/// Propagates create-once publication or report-serialization [`ProcessFailure`].
pub fn publish_prepared_selftest<Bound, Failure>(
    prepared: Result<Bound, Failure>,
    provider: Option<&mut SelftestNumericalProvider<'_>>,
    unimplemented_failure: impl FnOnce() -> Failure,
    build_report: impl FnOnce(
        &Bound,
        &mut SelftestNumericalProvider<'_>,
    ) -> Result<EngineReport, Failure>,
    publish_report: impl FnOnce(&EngineReport) -> Result<(), ProcessFailure>,
    publish_failure: impl FnOnce(Failure) -> Result<i32, ProcessFailure>,
) -> Result<i32, ProcessFailure> {
    if let (Ok(bound), Some(provider)) = (&prepared, provider) {
        return match build_report(bound, provider) {
            Ok(report) => {
                let code = report.exit_code();
                publish_report(&report)?;
                Ok(code)
            }
            Err(failure) => publish_failure(failure),
        };
    }
    let failure = prepared.err().unwrap_or_else(unimplemented_failure);
    publish_failure(failure)
}
