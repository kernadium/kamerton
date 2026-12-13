//! State-consumer policy: complete producer joins, distinct from graph-only authority.

use super::{Failure, classify, reset, update_generation};
use crate::BurnParameterGenerationId;
use kamerton_contracts::v1::{
    ArtifactReference, ConsumedStateMismatch, EngineRequest, SuccessfulProducerReport,
};
use kamerton_runner_support::AuthenticatedInputs;

#[cfg(test)]
use kamerton_contracts::v1::CONSUMED_STATE_ROLES as STATE;

#[cfg(test)]
mod when_training_producer_is_joined_tests;

pub(in crate::process) fn adopt_state(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    descriptor_generation: &str,
) -> Result<Option<BurnParameterGenerationId>, Failure> {
    if !request
        .inputs()
        .iter()
        .any(|input| input.name() == "parameter_state_report")
    {
        return Ok(None);
    }
    let bytes = authenticated
        .bytes("parameter_state_report")
        .ok_or_else(|| (4, "parameter state report was not authenticated".into()))?;
    let report = SuccessfulProducerReport::decode(bytes).map_err(classify)?;
    require_state(&report, request.inputs())?;
    let generation = if report.verb() == "reset-neurons" {
        let event = request
            .inputs()
            .iter()
            .find(|input| input.name() == "last_reset_event");
        reset::generation(&report, event, authenticated)?
    } else {
        // An update preserves the ledger and its last event. The separate lineage join below
        // the checkpoint boundary authenticates that event; graph-only pairing is not this rule.
        update_generation(&report, false)?
    };
    if generation != descriptor_generation {
        return Err((
            2,
            "producer and optimizer descriptor generations differ".into(),
        ));
    }
    BurnParameterGenerationId::parse(&generation)
        .map(Some)
        .ok_or_else(|| (4, "producer generation is not a SHA-256".into()))
}

fn require_state(
    report: &SuccessfulProducerReport,
    consumed: &[ArtifactReference],
) -> Result<(), Failure> {
    report
        .require_consumed_next_state(consumed)
        .map_err(|mismatch| match mismatch {
            ConsumedStateMismatch::MissingConsumedRole => {
                (2, "consumed training-state role absent".into())
            }
            ConsumedStateMismatch::ContentMismatch => (
                2,
                "consumed training state differs from producer next state".into(),
            ),
        })
}
