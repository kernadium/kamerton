//! Ordinary apply-optimizer: authenticate, update private owners, then publish four outputs atomically.

use super::super::ArtifactPublicationPlan;
use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::publication::verb_publication::{
    PreparedOutcome, ReportProvenance, publish_state_outcome,
};
use super::super::training::training_state::bytes;
use super::super::training::training_step::StateIdentity;
use crate::configuration::ParameterShapePlan;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
) -> Result<i32, ProcessFailure> {
    let mut admitted_source_configuration = None;
    let outcome = prepare(request, authenticated, &mut admitted_source_configuration);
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
    authenticated: &AuthenticatedInputs,
    admitted_source_configuration: &mut Option<String>,
) -> PreparedOutcome {
    let configuration = super::apply_request::admit(request).map_err(OperationFailure::usage)?;
    let payload = bytes(authenticated, "gradient_snapshot")?;
    let authority = super::apply_snapshot::admit(
        request,
        &configuration,
        bytes(authenticated, "gradient_snapshot_report")?,
        payload,
    )?;
    let plan = ParameterShapePlan::new(configuration.model_configuration());
    let freeze = super::super::training::training_freeze::admit(
        bytes(authenticated, "freeze_selection")?,
        &plan,
    )?;
    let mut state = super::apply_state::load(request, authenticated, &configuration, &authority)?;
    let source_configuration = state.source_configuration()?.to_owned();
    *admitted_source_configuration = Some(source_configuration.clone());
    let gradients =
        super::apply_gradients::SnapshotGradients::admit(plan, authority.generation, payload)?;
    let phase = super::optimizer_phase_identity::OptimizerPhaseIdentity::from_snapshot(
        &configuration,
        authority.fingerprint,
        &authority.input,
        &authority.target,
    )?;
    let before = StateIdentity::capture(&state);
    super::native_optimizer::PreparedOptimizerStep::prepare_bound(
        &state.engine,
        &state.optimizer,
        &configuration,
        (&gradients.source(), &phase),
        &freeze,
        &state.initialization,
    )?
    .adopt(&mut state.engine, &mut state.optimizer)?;
    let after = StateIdentity::capture(&state);
    let parameters = crate::engine::dump_state(&state.engine, configuration.model_configuration())?
        .into_parts()
        .0;
    let optimizer = super::native_optimizer::dump_optimizer(
        state.engine.parameter_registry(),
        &state.optimizer,
        &configuration,
        &state.initialization,
    )?;
    let (descriptor, tensorpack, ledger) = optimizer.into_parts();
    let members = vec![
        ("next_parameters", parameters),
        ("next_optimizer_state", descriptor),
        ("next_optimizer_state_tensorpack", tensorpack),
        ("next_neuron_reset_ledger", ledger),
    ];
    let outputs = references(request, &members)?;
    let provenance = ReportProvenance {
        update_evidence: Some(super::super::training::training_evidence::update(
            request, &before, &after, &outputs,
        )?),
        source_state_configuration_sha256: Some(&source_configuration),
        ..ReportProvenance::default()
    };
    Ok((members, provenance.into_json()))
}

fn references(
    request: &EngineRequest,
    members: &[(&str, Vec<u8>)],
) -> Result<Vec<ArtifactReference>, OperationFailure> {
    kamerton_runner_support::member_references(request, |role| {
        members
            .iter()
            .find(|(name, _)| *name == role)
            .map(|(_, bytes)| bytes.as_slice())
    })
    .map_err(OperationFailure::failed)
}
