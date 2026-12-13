//! Burn-owned reset producer authority. Parsing is shared; no reset is replayed here.

use super::Failure;
use kamerton_contracts::v1::{
    ArtifactContentIdentity, ArtifactReference, OptimizerResetEvent, ProtocolJsonValue,
    SuccessfulProducerReport, encode_optimizer_reset_event, parse_optimizer_reset_event,
};
use kamerton_runner_support::AuthenticatedInputs;

#[cfg(test)]
mod when_reset_representation_is_consumed_tests;

pub(super) fn generation(
    report: &SuccessfulProducerReport,
    event: Option<&ArtifactReference>,
    authenticated: &AuthenticatedInputs,
) -> Result<String, Failure> {
    let empty = ProtocolJsonValue::Array(Box::new([]));
    if report.provenance("update_evidence") != Some(&ProtocolJsonValue::Null)
        || report.provenance("train_steps") != Some(&empty)
        || report.provenance("snapshots") != Some(&empty)
        || !matches!(
            report.provenance("source_state_configuration_sha256"),
            Some(ProtocolJsonValue::String(_))
        )
    {
        return Err((4, "reset producer provenance is invalid".into()));
    }
    let event = event.ok_or_else(|| (2, "reset producer requires last_reset_event".into()))?;
    if !report
        .output("neuron_reset_event")
        .is_some_and(|published| {
            ArtifactContentIdentity::of(published).same_content(&ArtifactContentIdentity::of(event))
        })
    {
        return Err((2, "event is not the producer's neuron_reset_event".into()));
    }
    let bytes = authenticated
        .bytes("last_reset_event")
        .ok_or_else(|| (4, "last reset event was not authenticated".into()))?;
    let event = decode(bytes)?;
    if report
        .output("next_neuron_reset_ledger")
        .map(ArtifactReference::sha256)
        != Some(event.post_generation_ledger_sha256())
    {
        return Err((
            2,
            "event post ledger differs from the producer's next ledger".into(),
        ));
    }
    Ok(event.post_parameter_generation_id().into())
}

pub(in crate::process) fn decode(bytes: &[u8]) -> Result<OptimizerResetEvent, Failure> {
    let parsed = parse_optimizer_reset_event(bytes).map_err(|reason| (4, reason.into()))?;
    if parsed.schema != "kamerton.neuron-reset-event/v1" {
        return Err((4, "reset event names an unsupported schema".into()));
    }
    if !["adamw32", "hybrid_blockwise_adamw8bit"]
        .contains(&parsed.values.optimizer_variant_identifier)
    {
        return Err((4, "reset event optimizer variant is unsupported".into()));
    }
    let event = OptimizerResetEvent::new(parsed.values, parsed.selected_slices)
        .map_err(|error| (4, error.to_string()))?;
    let canonical = encode_optimizer_reset_event(&event).map_err(|error| (4, error.to_string()))?;
    if canonical != bytes {
        return Err((4, "reset event is not canonical".into()));
    }
    Ok(event)
}
