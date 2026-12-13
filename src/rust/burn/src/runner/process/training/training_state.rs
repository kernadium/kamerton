//! Complete ordinary initial/later/reset state adoption; no implicit fresh-state substitution.

use super::{
    graph,
    parameter_authority::{self, Failure},
};
use crate::engine::{BurnParameterGenerationId, capture_parameters};
use crate::runner::{BurnOptimizerStateLoadArtifacts, BurnTrainingState, load_optimizer_state};
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationError, InitializationRecord,
    decode_optimizer_state_artifact,
};
use kamerton_contracts::v1::{
    ArtifactContentIdentity, EngineRequest, decode_neuron_reset_generation_ledger,
};
use kamerton_runner_support::AuthenticatedInputs;

#[path = "training_state/errors.rs"]
pub(in crate::process) mod errors;
#[cfg(test)]
#[path = "training_state/when_initial_authority_is_selected_tests.rs"]
mod when_initial_authority_is_selected_tests;

/// Authenticated source and initial lineage captured immediately after native state admission.
pub(super) struct BeforeIdentity {
    pub(super) source_configuration: String,
    pub(super) parameter_generation: String,
    pub(super) update_count: u64,
}

pub(super) fn before_identity(
    state: &BurnTrainingState,
    admitted_source: &mut Option<String>,
) -> BeforeIdentity {
    let source_configuration = state
        .optimizer_state_source_configuration_sha256()
        .to_owned();
    *admitted_source = Some(source_configuration.clone());
    BeforeIdentity {
        source_configuration,
        parameter_generation: state.engine().parameter_generation_id().as_str().to_owned(),
        update_count: state.optimizer_state().cohort_ages().update_count_value(),
    }
}

pub(super) fn freeze(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<crate::optimizer::OptimizerFreezeSelection, Failure> {
    use kamerton_contracts::v1::{FreezeLeafDecodeError, decode_freeze_ordinals};
    let ordinals = decode_freeze_ordinals(input_bytes(authenticated, "freeze_selection")?)
        .map_err(|error| {
            let code = match error {
                FreezeLeafDecodeError::Encoding => 4,
                FreezeLeafDecodeError::Selection => 2,
            };
            (code, format!("freeze selection: {error:?}"))
        })?;
    crate::optimizer::OptimizerFreezeSelection::new(
        configuration.model_configuration(),
        &ordinals,
        graph::declared(request, "freeze_selection")?.sha256(),
    )
    .map_err(|error| (2, error.to_string()))
}

pub(super) fn load(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
) -> Result<(BurnTrainingState, BurnParameterGenerationId), Failure> {
    load_authority(request, authenticated, configuration, None)
}

pub(super) fn load_authority(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: AdmittedConfiguration,
    snapshot: Option<(&str, &str)>,
) -> Result<(BurnTrainingState, BurnParameterGenerationId), Failure> {
    let bytes = |role| input_bytes(authenticated, role);
    let descriptor_ref = graph::declared(request, "optimizer_state")?;
    let descriptor_bytes = bytes("optimizer_state")?;
    let descriptor = decode_optimizer_state_artifact(
        descriptor_bytes,
        descriptor_bytes.len() as u64,
        descriptor_ref.sha256(),
    )
    .map_err(|error| (4, error.to_string()))?;
    let adopted = match snapshot {
        Some((generation, _)) => Some(
            BurnParameterGenerationId::parse(generation)
                .ok_or_else(|| (4, "snapshot generation malformed".into()))?,
        ),
        None => parameter_authority::adopt_state(
            request,
            authenticated,
            descriptor.parameter_generation_id(),
        )?,
    };
    let require_initial_state = snapshot.map_or(adopted.is_none(), |(generation, fingerprint)| {
        generation == fingerprint
    });
    let record_ref = graph::declared(request, "initialization_record")?;
    let (record, empty_ledger) = admit_lineage(request, authenticated, &configuration)?;
    let (engine, fingerprint) = capture_parameters(
        &configuration,
        bytes("parameters")?,
        graph::declared(request, "parameters")?.sha256(),
        adopted,
    )
    .map_err(graph::state_failure)?;
    if snapshot.is_some_and(|(_, expected)| expected != fingerprint.as_str()) {
        return Err((
            2,
            "snapshot parameter fingerprint differs from parameter bytes".into(),
        ));
    }
    if engine.parameter_generation_id().as_str() != descriptor.parameter_generation_id() {
        return Err((
            2,
            "optimizer descriptor generation differs from parameter authority".into(),
        ));
    }
    let mut state =
        BurnTrainingState::new(configuration, engine, record.clone(), record_ref.sha256())
            .map_err(|error| (2, error.to_string()))?;
    load_optimizer_state(
        &mut state,
        BurnOptimizerStateLoadArtifacts::new(
            descriptor_bytes,
            bytes("optimizer_state_tensorpack")?,
            bytes("neuron_reset_ledger")?,
            descriptor_bytes.len() as u64,
            descriptor_ref.sha256(),
        ),
    )
    .map_err(errors::load)?;
    if require_initial_state {
        require_initial(
            request,
            &record,
            (
                state.engine().parameter_generation_id().as_str(),
                fingerprint.as_str(),
            ),
            state.optimizer_state().cohort_ages().update_count_value(),
            empty_ledger,
        )?;
    }
    Ok((state, fingerprint))
}

fn admit_lineage(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
) -> Result<(InitializationRecord, bool), Failure> {
    let bytes = |role| input_bytes(authenticated, role);
    let record_ref = graph::declared(request, "initialization_record")?;
    let record_bytes = bytes("initialization_record")?;
    require_canonical_record(record_bytes)?;
    let record = InitializationRecord::admit(
        record_bytes,
        record_bytes.len() as u64,
        record_ref.sha256(),
        configuration.model_configuration(),
    )
    .map_err(|error| {
        let code = if matches!(error, ConfigurationError::Semantic(_)) {
            2
        } else {
            4
        };
        (code, error.to_string())
    })?;
    let ledger_bytes = bytes("neuron_reset_ledger")?;
    let ledger = decode_neuron_reset_generation_ledger(ledger_bytes)
        .map_err(|error| (4, error.to_string()))?;
    record
        .require_training_lineage(
            configuration.model_configuration(),
            ledger.initialization_event_identity_sha256(),
        )
        .map_err(|error| (2, error.to_string()))?;
    require_event(request, authenticated, configuration, &record, &ledger)?;
    Ok((record, ledger.entries().is_empty()))
}

fn require_canonical_record(bytes: &[u8]) -> Result<(), Failure> {
    use kamerton_contracts::v1::{canonicalize_protocol_json, parse_json};
    let value = parse_json(bytes).map_err(|error| (4, error.to_string()))?;
    let canonical = canonicalize_protocol_json(&value).map_err(|error| (4, error.to_string()))?;
    if canonical != bytes {
        return Err((4, "initialization record is not canonical JSON".into()));
    }
    Ok(())
}

fn require_initial(
    request: &EngineRequest,
    record: &InitializationRecord,
    (generation, fingerprint): (&str, &str),
    update_count: u64,
    empty_ledger: bool,
) -> Result<(), Failure> {
    let same = |saved: Option<&kamerton_contracts::v1::ArtifactReference>, role| {
        saved
            .zip(request.inputs().iter().find(|input| input.name() == role))
            .is_some_and(|(saved, current)| {
                ArtifactContentIdentity::of(saved)
                    .same_content(&ArtifactContentIdentity::of(current))
            })
    };
    if record.parameter_generation_id() != fingerprint
        || generation != fingerprint
        || !same(Some(record.parameter_tensorpack()), "parameters")
        || !same(
            record.initial_state_tensorpack(),
            "optimizer_state_tensorpack",
        )
        || update_count != 0
        || !empty_ledger
    {
        return Err((
            2,
            "state without a producer report must be the exact initialized state".into(),
        ));
    }
    Ok(())
}

fn require_event(
    request: &EngineRequest,
    authenticated: &AuthenticatedInputs,
    configuration: &AdmittedConfiguration,
    record: &InitializationRecord,
    ledger: &kamerton_contracts::v1::NeuronResetGenerationLedger,
) -> Result<(), Failure> {
    let supplied = request
        .inputs()
        .iter()
        .any(|input| input.name() == "last_reset_event");
    if supplied == ledger.entries().is_empty() {
        return Err((
            2,
            "last_reset_event is required exactly while the ledger has entries".into(),
        ));
    }
    if !supplied {
        return Ok(());
    }
    let event =
        parameter_authority::reset::decode(input_bytes(authenticated, "last_reset_event")?)?;
    crate::optimizer::require_reset_lineage(
        configuration,
        record,
        ledger,
        graph::declared(request, "neuron_reset_ledger")?.sha256(),
        &event,
    )
    .map_err(|reason| (2, reason.into()))
}

pub(super) fn input_bytes<'a>(
    authenticated: &'a AuthenticatedInputs,
    role: &str,
) -> Result<&'a [u8], Failure> {
    authenticated
        .bytes(role)
        .ok_or_else(|| (4, format!("authenticated {role} bytes absent")))
}
