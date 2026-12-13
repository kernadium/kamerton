//! Ordinary resumed multi-step train with a single four-artifact report-last transaction.

use super::super::ArtifactPublicationPlan;
use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::train_sequence::TrainResult;
use kamerton_contracts::v1::{EngineRequest, ProtocolJsonValue};
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let mut admitted_source_configuration = None;
    let outcome = prepare(request, authenticated, &mut admitted_source_configuration)
        .map(|(result, provenance)| (result.final_step.into_final_members(), provenance));
    super::super::publication::verb_publication::publish_state_outcome(
        request,
        request_sha256,
        plan,
        admitted_source_configuration.as_deref(),
        outcome,
    )
}

fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    admitted_source_configuration: &mut Option<String>,
) -> Result<(TrainResult, ProtocolJsonValue), OperationFailure> {
    let result = prepare_result(request, authenticated, admitted_source_configuration)?;
    complete_result(request, result)
}

pub(in crate::runner) fn complete_result(
    request: &EngineRequest,
    result: TrainResult,
) -> Result<(TrainResult, ProtocolJsonValue), OperationFailure> {
    let outputs = super::training_application::output_references(request, &result.final_step)?;
    let provenance = super::train_evidence::provenance(request, &result, &outputs)?;
    Ok((result, provenance))
}

/// Executes the ordinary resident sequence, retaining state between its steps.
pub(in crate::runner) fn prepare_result(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    admitted_source_configuration: &mut Option<String>,
) -> Result<TrainResult, OperationFailure> {
    let mut prepared = super::resident_sequence::PreparedTrain::new(
        request,
        authenticated,
        admitted_source_configuration,
    )?;
    prepared.run(prepared.work_limit())?;
    prepared.finish()
}
