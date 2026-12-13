//! Burn-owned selection and content joins for optional later/reset graph generations.

use crate::BurnParameterGenerationId;
use kamerton_contracts::v1::{
    ArtifactContentIdentity, EngineRequest, ProtocolJsonValue, SuccessfulProducerReport,
    SuccessfulProducerReportDecodeError, validate_update_provenance,
};
use kamerton_runner_support::AuthenticatedInputs;

pub(super) mod reset;
#[cfg(any(feature = "cpu", feature = "rocm"))]
mod state;
#[cfg(any(feature = "cpu", feature = "rocm"))]
pub(super) use state::adopt_state;
#[cfg(test)]
mod when_producer_evidence_is_consumed_tests;

pub(super) type Failure = (u8, String);

pub(super) fn adopt(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
) -> Result<Option<BurnParameterGenerationId>, Failure> {
    let supplied = |role: &str| request.inputs().iter().find(|value| value.name() == role);
    let event = supplied("last_reset_event");
    if supplied("parameter_state_report").is_none() {
        return if event.is_none() {
            Ok(None)
        } else {
            Err((2, "last_reset_event requires its producer report".into()))
        };
    }
    let bytes = authenticated
        .bytes("parameter_state_report")
        .ok_or_else(|| (4, "parameter state report was not authenticated".into()))?;
    let report = SuccessfulProducerReport::decode(bytes).map_err(classify)?;
    let parameters = supplied("parameters").ok_or_else(|| (2, "parameters absent".into()))?;
    let published = report
        .output("next_parameters")
        .ok_or_else(|| (2, "producer publishes no next_parameters".into()))?;
    if !ArtifactContentIdentity::of(parameters)
        .same_content(&ArtifactContentIdentity::of(published))
    {
        return Err((
            2,
            "parameters differ from the producer's next_parameters".into(),
        ));
    }
    let generation = if report.verb() == "reset-neurons" {
        reset::generation(&report, event, authenticated)?
    } else {
        update_generation(&report, event.is_some())?
    };
    BurnParameterGenerationId::parse(&generation)
        .map(Some)
        .ok_or_else(|| (4, "producer generation is not a SHA-256".into()))
}

fn update_generation(
    report: &SuccessfulProducerReport,
    has_event: bool,
) -> Result<String, Failure> {
    if has_event || !["apply-optimizer", "train-step", "train"].contains(&report.verb()) {
        return Err((
            2,
            "unsupported producer or reset event supplied for an update producer".into(),
        ));
    }
    let after = validate_update_provenance(report).map_err(classify)?;
    let Some(ProtocolJsonValue::String(generation)) =
        after.object_member("parameter_generation_id")
    else {
        return Err((4, "validated update generation is absent".into()));
    };
    Ok(generation.to_string())
}

pub(super) fn classify(error: SuccessfulProducerReportDecodeError) -> Failure {
    match error {
        SuccessfulProducerReportDecodeError::Malformed(reason) => (4, reason.into()),
        SuccessfulProducerReportDecodeError::Unbound(reason) => (2, reason.into()),
    }
}
