//! One imported-gradient transition on fully authenticated resumed native state.

use super::super::{
    PublishedPhase, batch_identity, graph, parameter_authority::Failure, training_state,
    update_publication,
};
use super::snapshot_authority;
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::EngineRequest;
use kamerton_runner_support::AuthenticatedInputs;

pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
    source: &mut Option<String>,
) -> Result<PublishedPhase, Failure> {
    let freeze = training_state::freeze(request, authenticated, &configuration)?;
    let snapshot = snapshot_authority::admit(request, authenticated, &configuration)?;
    let (mut state, _) = training_state::load_authority(
        request,
        authenticated,
        configuration,
        Some((
            &snapshot.parameter_generation_id,
            &snapshot.parameter_fingerprint_sha256,
        )),
    )?;
    let admitted_source = state
        .optimizer_state_source_configuration_sha256()
        .to_owned();
    *source = Some(admitted_source.clone());
    let before_generation = state.engine().parameter_generation_id().as_str().to_owned();
    let before_count = state.optimizer_state().cohort_ages().update_count_value();
    let batch = batch_identity::contents(
        kamerton_contracts::v1::snapshot_json::content(&snapshot_authority::original(
            &snapshot.input,
        )),
        kamerton_contracts::v1::snapshot_json::content(&snapshot_authority::original(
            &snapshot.target,
        )),
    )?;
    let gradients = crate::engine::import_gradients(
        state.engine(),
        training_state::input_bytes(authenticated, "gradient_snapshot")?,
        graph::declared(request, "gradient_snapshot")?.sha256(),
        &batch,
    )
    .map_err(graph::state_failure)?;
    super::super::ordinary_capability::require(state.configuration().execution_configuration())?;
    state
        .apply_snapshot_gradients(&gradients, &freeze)
        .map_err(super::super::outcome::execution_failure)?;
    let products = update_publication::state_products(&state)?;
    let provenance = update_publication::provenance(
        request,
        &products,
        vec![],
        &admitted_source,
        (&before_generation, before_count),
        (
            state.engine().parameter_generation_id().as_str(),
            state.optimizer_state().cohort_ages().update_count_value(),
        ),
    )?;
    Ok((products, provenance))
}
