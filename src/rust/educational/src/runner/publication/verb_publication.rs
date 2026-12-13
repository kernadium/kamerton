//! Shared publication of one prepared ordinary verb: its success members or its failure report,
//! and the report provenance every ordinary verb carries.

use super::super::operation_error::{OperationFailure, OperationFailureClass};
use super::super::snapshot::snapshot_json::{array, object, string};
use super::super::{ArtifactPublicationPlan, publish_artifacts};
use kamerton_contracts::v1::{
    EngineReport, EngineRequest, FAILED_EXIT_CODE, FAILED_STATUS, IO_OR_FORMAT_ERROR_EXIT_CODE,
    IO_OR_FORMAT_ERROR_STATUS, NON_FINITE_EXIT_CODE, NON_FINITE_STATUS, ProtocolError,
    ProtocolJsonValue, SUCCESS_EXIT_CODE, USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
    USAGE_OR_CONFIGURATION_ERROR_STATUS,
};
use kamerton_runner_support::ProcessFailure;

/// Output members of one successful ordinary verb: each declared role with its artifact bytes.
pub(in crate::runner) type PublishedMembers = Vec<(&'static str, Vec<u8>)>;

/// One prepared ordinary verb: its output members and report provenance, or its failure.
pub(in crate::runner) type PreparedOutcome =
    Result<(PublishedMembers, ProtocolJsonValue), OperationFailure>;

/// The five provenance members of one ordinary report, published in their fixed protocol order.
///
/// Ordinary verbs never carry self-test evidence; an absent member publishes as an empty list or
/// as null.
#[derive(Default)]
pub(in crate::runner) struct ReportProvenance<'source> {
    /// Gradient or activation-cache snapshots projected by this verb.
    pub(in crate::runner) snapshots: Vec<ProtocolJsonValue>,
    /// Inline steps of one multi-step `train`.
    pub(in crate::runner) train_steps: Vec<ProtocolJsonValue>,
    /// Before and after state identities of an applied update.
    pub(in crate::runner) update_evidence: Option<ProtocolJsonValue>,
    /// Configuration digest of the source state this verb loaded, when it loaded one.
    pub(in crate::runner) source_state_configuration_sha256: Option<&'source str>,
}

impl ReportProvenance<'_> {
    /// Projects the five members as one protocol object.
    pub(in crate::runner) fn into_json(self) -> ProtocolJsonValue {
        object(vec![
            ("snapshots", array(self.snapshots)),
            ("train_steps", array(self.train_steps)),
            ("selftest", ProtocolJsonValue::Null),
            (
                "update_evidence",
                self.update_evidence.unwrap_or(ProtocolJsonValue::Null),
            ),
            (
                "source_state_configuration_sha256",
                self.source_state_configuration_sha256
                    .map_or(ProtocolJsonValue::Null, string),
            ),
        ])
    }
}

/// Provenance of a report that projects no snapshot and loaded no source state.
pub(in crate::runner) fn empty_provenance() -> ProtocolJsonValue {
    ReportProvenance::default().into_json()
}

/// Publishes one prepared verb that loads no source state: its members, or its failure report.
pub(in crate::runner) fn publish_outcome(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    outcome: PreparedOutcome,
) -> Result<i32, ProcessFailure> {
    publish_state_outcome(request, request_sha256, plan, None, outcome)
}

/// Publishes one prepared state-consuming verb: its members, or a failure report that keeps the
/// source state configuration admitted before the failure.
pub(in crate::runner) fn publish_state_outcome(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    admitted_source_configuration: Option<&str>,
    outcome: PreparedOutcome,
) -> Result<i32, ProcessFailure> {
    match outcome {
        Ok((members, provenance)) => {
            publish_success(request, request_sha256, plan, members, provenance)
        }
        Err(failure) => {
            let provenance = ReportProvenance {
                source_state_configuration_sha256: admitted_source_configuration,
                ..ReportProvenance::default()
            };
            publish_failure_with_provenance(
                request,
                request_sha256,
                plan,
                failure,
                provenance.into_json(),
            )
        }
    }
}

pub(in crate::runner) fn publish_success(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    members: PublishedMembers,
    provenance: ProtocolJsonValue,
) -> Result<i32, ProcessFailure> {
    let _receipt = kamerton_runner_support::publish_success_members(
        request,
        request_sha256,
        plan,
        members,
        provenance,
        ("rust_educational", |execution| {
            super::super::protocol::execution_resolution::resolve_execution(execution).is_ok()
        }),
    )
    .map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(SUCCESS_EXIT_CODE)
}

pub(in crate::runner) fn publish_failure(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    failure: OperationFailure,
) -> Result<i32, ProcessFailure> {
    publish_failure_with_provenance(request, request_sha256, plan, failure, empty_provenance())
}

fn publish_failure_with_provenance(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    failure: OperationFailure,
    provenance: ProtocolJsonValue,
) -> Result<i32, ProcessFailure> {
    let (status, code, reason, reached) = failure_classification(request, &failure.class);
    let error = ProtocolError::new(reason, failure.message, reached)
        .map_err(|_| ProcessFailure::IoOrFormat)?;
    let report = failure_report(request, request_sha256, status, code, error, provenance);
    let _receipt =
        publish_artifacts(plan, &report, Vec::new()).map_err(|_| ProcessFailure::IoOrFormat)?;
    Ok(code)
}

/// Builds the no-output failure report that echoes the requested execution as resolved, through
/// the Rust-family report envelope.
pub(in crate::runner) fn failure_report(
    request: &EngineRequest,
    request_sha256: &str,
    status: &str,
    exit_code: i32,
    error: ProtocolError,
    provenance: ProtocolJsonValue,
) -> EngineReport {
    kamerton_runner_support::non_result_error_report(
        request,
        request_sha256,
        kamerton_runner_support::NonResultErrorOutcome {
            status,
            exit_code,
            error,
            inputs: request.inputs().into(),
            resolved_execution: request.requested_execution().clone(),
        },
        provenance,
    )
}

/// Ordinary failure classification, shared by file and memory boundaries.
pub(in crate::runner) fn failure_classification(
    request: &EngineRequest,
    class: &OperationFailureClass,
) -> (&'static str, i32, String, Option<Box<str>>) {
    let phase = request.verb().replace('-', "_");
    let io_reason = format!("invalid_{phase}_artifact");
    let failed_reason = format!("{phase}_failed_after_admission");
    match class {
        OperationFailureClass::Usage => (
            USAGE_OR_CONFIGURATION_ERROR_STATUS,
            USAGE_OR_CONFIGURATION_ERROR_EXIT_CODE,
            "invalid_request_or_configuration".to_owned(),
            None,
        ),
        OperationFailureClass::Io => (
            IO_OR_FORMAT_ERROR_STATUS,
            IO_OR_FORMAT_ERROR_EXIT_CODE,
            io_reason,
            None,
        ),
        OperationFailureClass::NonFinite => (
            NON_FINITE_STATUS,
            NON_FINITE_EXIT_CODE,
            "non_finite".to_owned(),
            None,
        ),
        OperationFailureClass::Failed => (FAILED_STATUS, FAILED_EXIT_CODE, failed_reason, None),
        OperationFailureClass::Unimplemented => (
            FAILED_STATUS,
            FAILED_EXIT_CODE,
            "operation_not_implemented".to_owned(),
            Some(format!("rust_educational.{}", request.verb()).into()),
        ),
    }
}
