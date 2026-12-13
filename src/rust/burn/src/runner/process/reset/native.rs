//! Loaded-state reset through the actual optimizer owner and report-last publication.

use super::{
    super::{PublishedPhase, parameter_authority::Failure, training_state, update_publication},
    material::MaterialProvider,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{
    EngineRequest, OptimizerResetCoordinate, ProtocolJsonValue,
    snapshot_json::{array, object, string},
};
use kamerton_runner_support::{AuthenticatedInputs, PublishedMember};

pub(super) fn prepare(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
    coordinates: &[OptimizerResetCoordinate],
    digest: &str,
    admitted_source: &mut Option<String>,
) -> Result<PublishedPhase, Failure> {
    let (mut state, _) = training_state::load(request, authenticated, configuration)?;
    let source = state
        .optimizer_state_source_configuration_sha256()
        .to_owned();
    *admitted_source = Some(source.clone());
    let before_count = state.optimizer_state().cohort_ages().update_count_value();
    super::super::ordinary_capability::require(state.configuration().execution_configuration())?;
    let provider = MaterialProvider {
        configuration: state.configuration(),
        initialization: state.initialization_record(),
        generation: state.engine().parameter_generation_id().as_str(),
    };
    let candidate = state
        .prepare_optimizer_reset(coordinates, digest, None, &provider)
        .map_err(super::super::outcome::execution_failure)?;
    state
        .adopt_optimizer_reset(candidate)
        .map_err(super::super::outcome::execution_failure)?;
    let publication = state
        .last_reset_publication()
        .ok_or_else(|| failed("reset publication absent"))?;
    if state.optimizer_state().cohort_ages().update_count_value() != before_count {
        return Err(failed("reset advanced update count"));
    }
    let mut products = update_publication::state_products(&state)?;
    let ledger = products
        .iter()
        .find(|member| member.name() == "next_neuron_reset_ledger")
        .ok_or_else(|| failed("reset ledger absent"))?;
    let ledger_sha256 = ledger.sha256().map_or_else(
        || kamerton_cryptography::sha256_hex(ledger.bytes()),
        str::to_owned,
    );
    if ledger_sha256 != publication.generation_ledger_sha256() {
        return Err(failed("reset publication ledger differs"));
    }
    products.push(PublishedMember::new(
        "neuron_reset_event",
        publication.event_payload().to_vec(),
    ));
    let provenance = object(vec![
        ("selftest", ProtocolJsonValue::Null),
        ("snapshots", array([])),
        ("source_state_configuration_sha256", string(source)),
        ("train_steps", array([])),
        ("update_evidence", ProtocolJsonValue::Null),
    ]);
    Ok((products, provenance))
}

fn failed(error: impl core::fmt::Display) -> Failure {
    (1, error.to_string())
}
