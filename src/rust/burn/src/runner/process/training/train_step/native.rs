//! Complete private loaded-state execution and one report-last ordinary training publication.

use super::super::{
    PublishedPhase, backward, graph, parameter_authority::Failure, snapshot, training_state,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::{AuthenticatedInputs, PublishedMember, RunnerInvocation};

use super::super::update_publication as publication;

pub(super) fn prepare(
    invocation: &RunnerInvocation,
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
    admitted_source: &mut Option<String>,
) -> Result<PublishedPhase, Failure> {
    let freeze = training_state::freeze(request, authenticated, &configuration)?;
    let (mut state, fingerprint) = training_state::load(request, authenticated, configuration)?;
    let before = training_state::before_identity(&state, admitted_source);
    let producer = snapshot::producer(
        invocation.source_context(),
        request.requested_execution().backend_id(),
    )?;
    let sources = graph::sources(request, authenticated, state.configuration())?;
    let target = sources
        .target
        .as_ref()
        .ok_or_else(|| (2, "training target absent".into()))?;
    super::super::ordinary_capability::require(state.configuration().execution_configuration())?;
    let prediction = state
        .forward(&sources.shape, &sources.values, &sources.batch_identity)
        .map_err(super::super::outcome::execution_failure)?;
    let (result, candidate) = state
        .prepare_inspected_training_step(
            &prediction,
            &target.view(),
            &sources.batch_identity,
            &freeze,
        )
        .map_err(super::super::outcome::execution_failure)?;
    let gradients = backward::gradients(result.gradient_registry())?;
    let snapshot = snapshot::gradient(
        request,
        state.configuration(),
        (&before.parameter_generation, fingerprint.as_str()),
        &gradients,
        producer,
    )?;
    let mut products = vec![
        PublishedMember::new(
            "output",
            graph::encode(
                "output",
                prediction.activation_data_type(),
                prediction.output_shape().dimensions(),
                graph::stored_payload(
                    prediction.output_values(),
                    prediction.activation_data_type(),
                ),
            )?,
        ),
        PublishedMember::new("backward_output", backward::backward_output(&result)?),
        PublishedMember::new("gradient_snapshot", gradients),
    ];
    state
        .adopt_training_step(candidate)
        .map_err(super::super::outcome::execution_failure)?;
    products.extend(publication::state_products(&state)?);
    let provenance = publication::provenance(
        request,
        &products,
        vec![snapshot],
        &before.source_configuration,
        (&before.parameter_generation, before.update_count),
        (
            state.engine().parameter_generation_id().as_str(),
            state.optimizer_state().cohort_ages().update_count_value(),
        ),
    )?;
    Ok((products, provenance))
}
