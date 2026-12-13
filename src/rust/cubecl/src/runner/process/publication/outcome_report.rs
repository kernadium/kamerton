//! Closed rust_cubecl report envelopes for outcomes that publish no result artifact.

use kamerton_contracts::v1::{
    ArtifactReference, CapabilityRefusal, EngineReport, EngineRequest, ProtocolError,
    ProtocolJsonValue,
};

/// Returns the closed PROTOCOL-001 provenance object for a report without snapshots, train
/// steps, selftest rows, optimizer update evidence, or consumed optimizer state.
///
/// Every rust_cubecl report carries these five members; a verb that later produces one of them fills
/// only that member under its own normative section.
pub(super) fn empty_provenance() -> ProtocolJsonValue {
    failure_provenance(None)
}

/// Closed failure provenance retains only an authenticated source descriptor's configuration.
pub(super) fn failure_provenance(source: Option<&str>) -> ProtocolJsonValue {
    kamerton_runner_support::failure_provenance(source)
}

/// One error outcome bound to its exact request identity.
pub(super) struct ErrorOutcome<'a> {
    pub(super) status: &'a str,
    pub(super) exit_code: i32,
    pub(super) error: ProtocolError,
    pub(super) inputs: Box<[ArtifactReference]>,
}

/// Builds the report for one error outcome with no published result artifact.
pub(super) fn error_report(
    request: &EngineRequest,
    request_sha256: &str,
    outcome: ErrorOutcome<'_>,
) -> EngineReport {
    error_report_with_provenance(request, request_sha256, outcome, empty_provenance())
}

pub(super) fn error_report_with_provenance(
    request: &EngineRequest,
    request_sha256: &str,
    outcome: ErrorOutcome<'_>,
    provenance: ProtocolJsonValue,
) -> EngineReport {
    build_error_report(
        request,
        request_sha256,
        outcome,
        provenance,
        request.requested_execution().clone(),
    )
}

#[cfg(test)]
pub(super) fn error_report_for_reporter(
    request: &EngineRequest,
    request_sha256: &str,
    outcome: ErrorOutcome<'_>,
    reporter: kamerton_contracts::v1::ExecutionConfiguration,
) -> EngineReport {
    build_error_report(
        request,
        request_sha256,
        outcome,
        empty_provenance(),
        reporter,
    )
}

fn build_error_report(
    request: &EngineRequest,
    request_sha256: &str,
    outcome: ErrorOutcome<'_>,
    provenance: ProtocolJsonValue,
    resolved_execution: kamerton_contracts::v1::ExecutionConfiguration,
) -> EngineReport {
    kamerton_runner_support::non_result_error_report(
        request,
        request_sha256,
        kamerton_runner_support::NonResultErrorOutcome {
            status: outcome.status,
            exit_code: outcome.exit_code,
            error: outcome.error,
            inputs: outcome.inputs,
            resolved_execution,
        },
        provenance,
    )
}

/// Builds the report for one capability refusal: exit 5, the refusal, and no error or artifact.
pub(super) fn refusal_report_with_source(
    request: &EngineRequest,
    request_sha256: &str,
    refusal: CapabilityRefusal,
    source: Option<&str>,
) -> EngineReport {
    kamerton_runner_support::capability_refusal_report(
        request,
        request_sha256,
        refusal,
        failure_provenance(source),
    )
}
