//! Ordinary reset over authenticated initial or producer-bound later state.

use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{ReportProvenance, publish_state_outcome};
use super::super::{ArtifactPublicationPlan, artifact_authentication::AuthenticatedInputs};
use super::native_reset::{PreparedReset, ResetAction, ResetResult};
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let mut admitted_source_configuration = None;
    let outcome = prepare(
        request,
        request_sha256,
        authenticated,
        &mut admitted_source_configuration,
    )
    .map(|result| {
        let provenance = ReportProvenance {
            source_state_configuration_sha256: Some(&result.source_configuration_sha256),
            ..ReportProvenance::default()
        };
        (result.members, provenance.into_json())
    });
    publish_state_outcome(
        request,
        request_sha256,
        plan,
        admitted_source_configuration.as_deref(),
        outcome,
    )
}

fn prepare(
    request: &EngineRequest,
    request_sha256: &str,
    authenticated: &AuthenticatedInputs,
    admitted_source_configuration: &mut Option<String>,
) -> Result<ResetResult, OperationFailure> {
    let admission = super::reset_request::admit(request).map_err(OperationFailure::usage)?;
    let configuration = &admission.configuration;
    let coordinates = super::reset_selection::admit(
        super::super::training::training_state::bytes(authenticated, "reset_selection")?,
        configuration.model_configuration(),
    )?;
    let mut state =
        super::super::training::training_state::load(request, authenticated, configuration)?;
    *admitted_source_configuration = Some(state.source_configuration()?.to_owned());
    let prepared = PreparedReset::prepare(
        &state.engine,
        &state.optimizer,
        &state.initialization,
        configuration,
        ResetAction {
            coordinates: &coordinates,
            ledger: super::super::training::training_state::bytes(
                authenticated,
                "neuron_reset_ledger",
            )?,
            request_sha256,
        },
    )?;
    prepared.adopt(&mut state.engine, &mut state.optimizer)
}
