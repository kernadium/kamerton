//! Later-generation adoption for graph consumers (PROTOCOL-001 `parameter_generation_authority`,
//! `graph_consumers` and `producer_report`).
//!
//! `backward` may supply `parameter_state_report` to adopt the generation an optimizer update
//! produced for exactly its parameters. The report is decoded only as the closed successful
//! EngineReport of an allowed producer; its `next_parameters` output must be the consumer's
//! parameters by content; its update evidence must be complete and bind the report's own
//! artifacts; only `after.parameter_generation_id` is taken. An invalid or stale report is refused
//! and never falls back to graph-only capture. A reset-neurons report yields the post-reset
//! generation of its own event, supplied as `last_reset_event`, which belongs only to that
//! producer (`reset_producer`). Train-step and train producers authenticate their update chain
//! before the final generation is adopted.

use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};

use crate::CubeClParameterGenerationId;

use super::artifact_authentication::AuthenticatedInputs;
use super::last_reset_event;
use super::operation_failure::OperationFailure;
use super::producer_bindings::ContentIdentity;
use super::producer_report::{ProducerReport, ProducerReportError};
use super::state_report;
use kamerton_contracts::v1::require_producer_sha256_member;

const ROLE: &str = "parameter_state_report";
/// Returns the generation adopted from a supplied `parameter_state_report`, else `None`.
pub(super) fn adopt(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
) -> Result<Option<CubeClParameterGenerationId>, OperationFailure> {
    let supplied = |role: &str| request.inputs().iter().find(|input| input.name() == role);
    if supplied(ROLE).is_none() {
        return Ok(None);
    }
    let bytes = authenticated
        .bytes(ROLE)
        .ok_or_else(|| OperationFailure::io("parameter state report was not authenticated"))?;
    let report = ProducerReport::decode(bytes).map_err(ProducerReportError::into_failure)?;
    let parameters = supplied("parameters")
        .ok_or_else(|| OperationFailure::usage("the parameters input is absent"))?;
    let event = supplied(last_reset_event::ROLE);
    let generation = if report.verb() == "reset-neurons" {
        if !report.output("next_parameters").is_some_and(|published| {
            ContentIdentity::of(published).same_content(&ContentIdentity::of(parameters))
        }) {
            return Err(OperationFailure::usage(
                "parameters differ from the producer's next_parameters",
            ));
        }
        state_report::reset_generation(&report, event, authenticated)?
    } else if event.is_some() {
        return Err(OperationFailure::usage(
            "last_reset_event accompanies only a reset-neurons parameter state report",
        ));
    } else {
        parameter_state_generation(&report, &ContentIdentity::of(parameters))
            .map_err(ProducerReportError::into_failure)?
            .into()
    };
    CubeClParameterGenerationId::parse(&generation)
        .map(Some)
        .ok_or_else(|| OperationFailure::io("adopted generation is not a SHA-256"))
}

/// Takes `after.parameter_generation_id` from an optimizer update that published `parameters`.
pub(super) fn parameter_state_generation(
    report: &ProducerReport,
    parameters: &ContentIdentity,
) -> Result<Box<str>, ProducerReportError> {
    let unbound = ProducerReportError::Unbound;
    if !matches!(report.verb(), "apply-optimizer" | "train-step" | "train") {
        return Err(unbound(
            "parameter state report names no optimizer update producer",
        ));
    }
    let published = report
        .output("next_parameters")
        .map(ContentIdentity::of)
        .ok_or(unbound("producer report publishes no next_parameters"))?;
    if !published.same_content(parameters) {
        return Err(unbound(
            "parameters differ from the producer's next_parameters",
        ));
    }
    let after = complete_update_evidence(report)?;
    require_producer_sha256_member(after, "parameter_generation_id").map_err(Into::into)
}

/// Validates representation only; consumer verb/content/state admission stays above.
pub(super) fn complete_update_evidence(
    report: &ProducerReport,
) -> Result<&ProtocolJsonValue, ProducerReportError> {
    kamerton_contracts::v1::validate_update_provenance(report.shared()).map_err(Into::into)
}
