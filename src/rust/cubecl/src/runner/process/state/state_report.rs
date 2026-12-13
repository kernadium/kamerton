//! `parameter_state_report` for state consumers (PROTOCOL-001 `parameter_generation_authority`
//! `state_consumers`, `producer_report` and `reset_producer`).
//!
//! A later training state is authority only through the report of the producer that published it:
//! the producer's four next-state outputs must be this request's parameters, descriptor, state
//! TensorPack and ledger by content, and the generation it yields must be the descriptor's. An
//! apply-optimizer report yields `after.parameter_generation_id` of its complete update evidence;
//! a reset-neurons report yields the post-reset generation of its neuron reset event, which the
//! consumer supplies again as `last_reset_event` and whose post-reset ledger is the report's. The
//! train-step and train producers authenticate their update chain before state adoption.

use kamerton_contracts::v1::{
    ArtifactReference, ConsumedStateMismatch, EngineRequest, ProtocolJsonValue,
};

use super::artifact_authentication::AuthenticatedInputs;
use super::last_reset_event;
use super::operation_failure::OperationFailure;
use super::parameter_state::parameter_state_generation;
use super::producer_bindings::ContentIdentity;
use super::producer_report::{ProducerReport, ProducerReportError};

const ROLE: &str = "parameter_state_report";

/// Joins a supplied report to the consumed state whose descriptor names `descriptor_generation`;
/// returns whether a report was supplied.
pub(super) fn join(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    descriptor_generation: &str,
) -> Result<bool, OperationFailure> {
    let supplied = |role: &str| request.inputs().iter().find(|input| input.name() == role);
    if supplied(ROLE).is_none() {
        return Ok(false);
    }
    let bytes = authenticated
        .bytes(ROLE)
        .ok_or_else(|| OperationFailure::io("parameter state report was not authenticated"))?;
    let report = ProducerReport::decode(bytes).map_err(ProducerReportError::into_failure)?;
    require_next_state(&report, request)?;
    let generation = match report.verb() {
        "reset-neurons" => {
            reset_generation(&report, supplied(last_reset_event::ROLE), authenticated)?
        }
        _ => {
            let parameters = supplied("parameters")
                .ok_or_else(|| OperationFailure::usage("the parameters input is absent"))?;
            parameter_state_generation(&report, &ContentIdentity::of(parameters))
                .map_err(ProducerReportError::into_failure)?
                .into()
        }
    };
    if generation != descriptor_generation {
        return Err(OperationFailure::usage(
            "the producer's generation is not the optimizer descriptor's",
        ));
    }
    Ok(true)
}

/// Requires each consumed state role to carry the content of the producer's next-state output.
fn require_next_state(
    report: &ProducerReport,
    request: &EngineRequest,
) -> Result<(), OperationFailure> {
    report
        .shared()
        .require_consumed_next_state(request.inputs())
        .map_err(|mismatch| match mismatch {
            ConsumedStateMismatch::MissingConsumedRole => {
                OperationFailure::usage("a consumed state role is absent")
            }
            ConsumedStateMismatch::ContentMismatch => {
                OperationFailure::usage("the consumed state is not the producer's next state")
            }
        })
}

/// Takes the post-reset generation of the report's own event, supplied as `last_reset_event`.
pub(super) fn reset_generation(
    report: &ProducerReport,
    event: Option<&ArtifactReference>,
    authenticated: &AuthenticatedInputs,
) -> Result<String, OperationFailure> {
    if report.provenance("update_evidence") != Some(&ProtocolJsonValue::Null)
        || report.provenance("train_steps") != Some(&ProtocolJsonValue::Array(Box::new([])))
        || report.provenance("snapshots") != Some(&ProtocolJsonValue::Array(Box::new([])))
        || !matches!(
            report.provenance("source_state_configuration_sha256"),
            Some(ProtocolJsonValue::String(_))
        )
    {
        return Err(OperationFailure::io("reset producer provenance is invalid"));
    }
    let event = event.ok_or_else(|| {
        OperationFailure::usage("a reset-neurons parameter state report requires last_reset_event")
    })?;
    if !report
        .output("neuron_reset_event")
        .is_some_and(|published| {
            ContentIdentity::of(published).same_content(&ContentIdentity::of(event))
        })
    {
        return Err(OperationFailure::usage(
            "last_reset_event is not the producer's neuron reset event",
        ));
    }
    let bytes = authenticated
        .bytes(last_reset_event::ROLE)
        .ok_or_else(|| OperationFailure::io("last reset event was not authenticated"))?;
    let decoded = last_reset_event::decode(bytes)?;
    if report
        .output("next_neuron_reset_ledger")
        .map(ArtifactReference::sha256)
        != Some(decoded.post_generation_ledger_sha256())
    {
        return Err(OperationFailure::usage(
            "the event's post-reset ledger is not the producer's next ledger",
        ));
    }
    Ok(decoded.post_parameter_generation_id().to_owned())
}
