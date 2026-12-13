//! Closed train shared roles and numerically ordered contiguous input/target pairs.

use super::{
    RequestDispatchError,
    train_sequence::{TrainAdmissionSurface, step_budget},
    train_step_request,
};
use kamerton_configuration::AdmittedConfiguration;
use kamerton_contracts::v1::{ArtifactReference, EngineRequest};
use std::collections::{BTreeMap, HashSet};

/// Exact ordinary protocol role denominator.
pub const SHARED_INPUTS: [&str; 6] = [
    "parameters",
    "optimizer_state",
    "optimizer_state_tensorpack",
    "neuron_reset_ledger",
    "initialization_record",
    "freeze_selection",
];
/// Exact ordinary protocol role denominator.
pub const FINAL_OUTPUTS: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

/// Complete immutable result of ordinary role admission.
pub struct TrainInputPair<'request> {
    /// Original eight-digit contiguous batch ordinal.
    pub ordinal: String,
    /// Authenticated raw input reference.
    pub input: &'request ArtifactReference,
    /// Authenticated raw target reference.
    pub target: &'request ArtifactReference,
}

/// Complete immutable result of ordinary role admission.
pub struct TrainAdmission<'request> {
    /// Exact authenticated current configuration.
    pub configuration: AdmittedConfiguration,
    /// Complete contiguous raw input/target pair roster.
    pub steps: Vec<TrainInputPair<'request>>,
}

#[derive(Default)]
struct Pair<'request> {
    input: Option<&'request ArtifactReference>,
    target: Option<&'request ArtifactReference>,
}

/// Admits the complete ordinary role/configuration inventory without executing any operator.
///
/// # Errors
/// Refuses missing, foreign, or contradictory declared roles/configuration or non-exact step
/// byte counts.
pub fn admit(request: &EngineRequest) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    let admitted = admit_roles(request, TrainAdmissionSurface::OneShot)?;
    step_budget::require_exact_step_extents(request, &admitted.configuration)?;
    Ok(admitted)
}

/// Shared role/configuration admission for ordinary (`OneShot`) and cyclic (`Session`)
/// train requests.
pub(super) fn admit_roles(
    request: &EngineRequest,
    surface: TrainAdmissionSurface,
) -> Result<TrainAdmission<'_>, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    let configuration = train_step_request::configuration(request)?;
    require_shared_inputs(request)?;
    let mut pairs = BTreeMap::new();
    let mut seen_non_step = HashSet::new();
    let mut has_control = false;
    for artifact in request.inputs() {
        if artifact.name().starts_with("step_") {
            add_pair(&mut pairs, artifact)?;
        } else {
            if !seen_non_step.insert(artifact.name()) {
                return Err(invalid("duplicate train shared input role"));
            }
            if surface == TrainAdmissionSurface::Session
                && artifact.name() == kamerton_contracts::v1::TRAIN_SEQUENCE_CONTROL_ROLE
            {
                kamerton_contracts::v1::require_train_sequence_control_format(artifact)
                    .map_err(invalid)?;
                has_control = true;
            } else {
                shared(artifact)?;
            }
        }
    }
    if seen_non_step.contains("last_reset_event")
        && !seen_non_step.contains("parameter_state_report")
    {
        return Err(invalid("last_reset_event requires parameter_state_report"));
    }
    if surface == TrainAdmissionSurface::Session && !has_control {
        return Err(invalid(
            "cyclic train session requires train_sequence_control",
        ));
    }
    require_outputs(request)?;
    Ok(TrainAdmission {
        configuration,
        steps: complete(pairs)?,
    })
}

fn require_shared_inputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    for name in SHARED_INPUTS {
        if request
            .inputs()
            .iter()
            .filter(|artifact| artifact.name() == name)
            .count()
            != 1
        {
            return Err(invalid(
                "train requires each shared state/selection input exactly once",
            ));
        }
    }
    Ok(())
}

fn shared(artifact: &ArtifactReference) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    if !SHARED_INPUTS.contains(&artifact.name())
        && !matches!(
            artifact.name(),
            "parameter_state_report" | "last_reset_event"
        )
    {
        return Err(invalid("unknown train shared input role"));
    }
    let (contract, media, _) = train_step_request::input_role(artifact.name())
        .ok_or(invalid("unknown train input identity"))?;
    if artifact.contract_id() != contract || artifact.media_type() != media {
        return Err(invalid("train shared input contract/media differs"));
    }
    Ok(())
}

fn add_pair<'request>(
    pairs: &mut BTreeMap<u32, Pair<'request>>,
    artifact: &'request ArtifactReference,
) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    let (ordinal, is_input) = kamerton_contracts::v1::train_step_role(artifact.name())
        .ok_or(invalid("invalid train pair role"))?;
    let ordinal = ordinal
        .parse::<u32>()
        .map_err(|_| invalid("invalid train ordinal"))?;
    if artifact.contract_id() != kamerton_tensorpack::CONTRACT_ID
        || artifact.media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(invalid("train step input must be TensorPack"));
    }
    let pair = pairs.entry(ordinal).or_default();
    let slot = if is_input {
        &mut pair.input
    } else {
        &mut pair.target
    };
    if slot.replace(artifact).is_some() {
        return Err(invalid("duplicate train step input role"));
    }
    Ok(())
}

fn complete(
    pairs: BTreeMap<u32, Pair<'_>>,
) -> Result<Vec<TrainInputPair<'_>>, RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    if pairs.is_empty() {
        return Err(invalid("train requires a nonempty sequence"));
    }
    let mut steps = Vec::new();
    for (ordinal, pair) in pairs {
        if ordinal as usize != steps.len() {
            return Err(invalid("train ordinals must be contiguous from zero"));
        }
        steps.push(TrainInputPair {
            ordinal: format!("{ordinal:08}"),
            input: pair
                .input
                .ok_or(invalid("train input pair is incomplete"))?,
            target: pair
                .target
                .ok_or(invalid("train target pair is incomplete"))?,
        });
    }
    Ok(steps)
}

fn require_outputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let invalid = RequestDispatchError::InvalidTrainingRequest;
    if request.expected_outputs().len() != FINAL_OUTPUTS.len() {
        return Err(invalid("train requires exactly four final-state outputs"));
    }
    for role in FINAL_OUTPUTS {
        let artifact = request
            .expected_outputs()
            .iter()
            .find(|artifact| artifact.name() == role)
            .ok_or(invalid("mandatory final-state output absent"))?;
        let (contract, media) =
            train_step_request::output_role(role).ok_or(invalid("unknown final-state output"))?;
        if artifact.contract_id() != contract || artifact.media_type() != media {
            return Err(invalid("train output contract/media differs"));
        }
    }
    Ok(())
}
