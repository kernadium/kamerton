//! Ordinary initial or producer-bound train-step through native owners and one publication transaction.

use super::super::artifact_authentication::AuthenticatedInputs;
use super::super::operation_error::OperationFailure;
use super::super::snapshot::snapshot_producer::SourceContext;
use super::{super::ArtifactPublicationPlan, training_request, training_state};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, ProtocolJsonValue};
use kamerton_runner_support::ProcessFailure;

pub(in crate::runner) fn execute(
    request: &EngineRequest,
    request_sha256: &str,
    plan: &ArtifactPublicationPlan,
    authenticated: &AuthenticatedInputs,
    source: Option<&SourceContext>,
) -> Result<i32, ProcessFailure> {
    let mut admitted_source_configuration = None;
    let outcome = prepare(
        request,
        authenticated,
        source,
        &mut admitted_source_configuration,
    )
    .map(|(step, provenance)| (step.into_members(), provenance));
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
    source: Option<&SourceContext>,
    admitted_source_configuration: &mut Option<String>,
) -> Result<(super::training_step::TrainingStep, ProtocolJsonValue), OperationFailure> {
    let (step, configuration, producer) = execute_step(
        request,
        authenticated,
        admitted_source_configuration,
        super::super::snapshot::snapshot_producer::ProducerEvidence::Required(source),
    )?;
    let producer = producer.ok_or_else(|| OperationFailure::failed("producer evidence absent"))?;
    let outputs = output_references(request, &step)?;
    let provenance =
        super::training_evidence::provenance(request, &configuration, &step, &outputs, producer)?;
    Ok((step, provenance))
}

pub(in crate::runner) fn output_references(
    request: &EngineRequest,
    step: &super::training_step::TrainingStep,
) -> Result<Vec<ArtifactReference>, OperationFailure> {
    kamerton_runner_support::member_references(request, |role| step.member(role))
        .map_err(OperationFailure::failed)
}

/// Runs one admitted step without serialization or platform publication.
pub(in crate::runner) fn execute_step(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    admitted_source_configuration: &mut Option<String>,
    evidence: super::super::snapshot::snapshot_producer::ProducerEvidence<'_>,
) -> Result<
    (
        super::training_step::TrainingStep,
        crate::configuration::AdmittedConfiguration,
        Option<ProtocolJsonValue>,
    ),
    OperationFailure,
> {
    let admission = training_request::admit(request).map_err(OperationFailure::usage)?;
    if admission.unactivated_variant {
        return Err(OperationFailure::unimplemented(
            "training diagnostic capture is not activated",
        ));
    }
    let configuration = admission.configuration;
    let plan = crate::configuration::ParameterShapePlan::new(configuration.model_configuration());
    let freeze = super::training_freeze::admit(
        training_state::bytes(authenticated, "freeze_selection")?,
        &plan,
    )?;
    let mut state = training_state::load(request, authenticated, &configuration)?;
    *admitted_source_configuration = Some(state.source_configuration()?.to_owned());
    let input =
        super::super::forward::forward_tensors::input(request, authenticated, &configuration)?;
    let target =
        super::super::forward::forward_tensors::target(request, authenticated, &configuration)?;
    let producer = evidence.resolve()?;
    let step = super::training_step::execute(
        &mut state,
        &configuration,
        &input.view().map_err(OperationFailure::usage)?,
        &target.view()?,
        &freeze,
    )?;
    Ok((step, configuration, producer))
}
