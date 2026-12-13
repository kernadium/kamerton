//! Closed inline train steps and one outer before/after state join, without private snapshots.

use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::ReportProvenance;
use super::train_sequence::TrainResult;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};

pub(in crate::runner) fn provenance(
    request: &EngineRequest,
    result: &TrainResult,
    outputs: &[ArtifactReference],
) -> Result<ProtocolJsonValue, OperationFailure> {
    let provenance = ReportProvenance {
        train_steps: result.steps.clone(),
        update_evidence: Some(super::training_evidence::update(
            request,
            &result.before,
            &result.final_step.after,
            outputs,
        )?),
        source_state_configuration_sha256: Some(&result.source_configuration_sha256),
        ..ReportProvenance::default()
    };
    Ok(provenance.into_json())
}
