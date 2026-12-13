//! Shared in-memory `train` request and authentication fixtures for Burn and CubeCL tests.

use super::{CONTROL_ROLE, TrainAdmissionSurface, TrainWork, admit_for_surface};
use crate::request_roles::forward_request::capture_policy;
use kamerton_configuration::{AdmittedConfiguration, INITIALIZATION_CONTRACT_ID};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OutputDeclaration, parse_json,
};
use kamerton_cryptography::sha256_hex;
use kamerton_runner_support::{AuthenticatedInputs, authenticate_memory_inputs_with_policy};
use std::error::Error;

/// Optimizer-state JSON artifact representation.
pub const OPTIMIZER_STATE: (&str, &str) = ("kamerton:optimizer_state:1.0", "application/json");
/// Protocol JSON artifact representation.
pub const PROTOCOL: (&str, &str) = (ENGINE_PROTOCOL_CONTRACT_ID, "application/json");
/// TensorPack binary artifact representation.
pub const TENSORPACK: (&str, &str) = (
    kamerton_tensorpack::CONTRACT_ID,
    kamerton_tensorpack::MEDIA_TYPE,
);
/// Initialization-record JSON artifact representation.
pub const INITIALIZATION: (&str, &str) = (INITIALIZATION_CONTRACT_ID, "application/json");

/// One admitted and memory-authenticated `train` request ready to construct `PreparedTrain`.
pub struct InMemoryTrainFixture {
    /// Admitted protocol request envelope.
    pub request: EngineRequest,
    /// Authenticated in-memory input artifacts.
    pub authenticated: AuthenticatedInputs,
    /// Admission surface matching whether `train_sequence_control` was supplied.
    pub surface: TrainAdmissionSurface,
    /// Admitted scalar work allowance (`PositivePrefix` for cyclic, `Exact` for one-shot).
    pub work: TrainWork,
}

/// Builds one content-addressed `ArtifactReference` for an in-memory test artifact.
#[must_use]
pub fn artifact_reference(
    name: &str,
    (contract, media): (&str, &str),
    bytes: &[u8],
) -> ArtifactReference {
    ArtifactReference::new(
        name.into(),
        contract.into(),
        media.into(),
        format!("{name}.bin").into(),
        bytes.len().to_string().into(),
        sha256_hex(bytes).into(),
    )
}

/// Repeats two step pairs alternating `0, 1, 0, 1, ...` for `count` steps.
#[must_use]
pub fn repeat_step_pairs(
    pair0: &(Vec<u8>, Vec<u8>),
    pair1: &(Vec<u8>, Vec<u8>),
    count: usize,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..count)
        .map(|step| {
            if step % 2 == 0 {
                pair0.clone()
            } else {
                pair1.clone()
            }
        })
        .collect()
}

fn train_expected_outputs(output_directory: &str) -> Box<[OutputDeclaration]> {
    [
        ("next_parameters", TENSORPACK),
        ("next_optimizer_state", OPTIMIZER_STATE),
        ("next_optimizer_state_tensorpack", TENSORPACK),
        ("next_neuron_reset_ledger", OPTIMIZER_STATE),
    ]
    .into_iter()
    .map(|(name, (contract, media))| {
        OutputDeclaration::new(
            name.into(),
            contract.into(),
            media.into(),
            format!("{output_directory}/{name}.bin").into(),
        )
    })
    .collect::<Vec<_>>()
    .into_boxed_slice()
}

/// Builds, admits, and authenticates an in-memory `train` request for `PreparedTrain` tests.
///
/// # Errors
///
/// Returns an error if configuration serialization, request admission, or memory authentication
/// fails.
pub fn admit_in_memory_train_fixture(
    request_id: &str,
    output_directory: &str,
    configuration: &AdmittedConfiguration,
    base_entries: &[(&str, (&str, &str), Vec<u8>)],
    pair_packs: &[(Vec<u8>, Vec<u8>)],
    cyclic_control: Option<&[u8]>,
) -> Result<InMemoryTrainFixture, Box<dyn Error>> {
    let mut owned: Vec<(String, (&str, &str), Vec<u8>)> = base_entries
        .iter()
        .map(|(name, kind, bytes)| ((*name).to_owned(), *kind, bytes.clone()))
        .collect();
    if let Some(control) = cyclic_control {
        owned.push((CONTROL_ROLE.to_owned(), PROTOCOL, control.to_vec()));
    }
    for (ordinal, (input, target)) in pair_packs.iter().enumerate() {
        owned.push((
            format!("step_{ordinal:08}_input"),
            TENSORPACK,
            input.clone(),
        ));
        owned.push((
            format!("step_{ordinal:08}_target"),
            TENSORPACK,
            target.clone(),
        ));
    }
    let inputs: Vec<ArtifactReference> = owned
        .iter()
        .map(|(name, kind, bytes)| artifact_reference(name, *kind, bytes))
        .collect();
    let request = EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: request_id.into(),
        verb: "train".into(),
        output_directory: output_directory.into(),
        requested_execution: configuration
            .execution_configuration()
            .to_protocol_execution(),
        allow_substitution: false,
        configuration: parse_json(&configuration.serialize()?)?,
        inputs: inputs.into_boxed_slice(),
        expected_outputs: train_expected_outputs(output_directory),
    });
    let surface = if cyclic_control.is_some() {
        TrainAdmissionSurface::Session
    } else {
        TrainAdmissionSurface::OneShot
    };
    let step_count = admit_for_surface(&request, surface)?.steps.len();
    let supplied: Vec<(&str, &[u8])> = owned
        .iter()
        .map(|(name, _, bytes)| (name.as_str(), bytes.as_slice()))
        .collect();
    let roles: Vec<&str> = owned.iter().map(|(name, _, _)| name.as_str()).collect();
    let policy = capture_policy(&request).map_err(|_| "train capture policy refused")?;
    let authenticated =
        authenticate_memory_inputs_with_policy(&request, &supplied, &roles, &policy)
            .map_err(|_| "memory authentication failed")?;
    let work = if cyclic_control.is_some() {
        TrainWork::for_session(&request, &authenticated, step_count)
            .map_err(|error| error.message)?
    } else {
        TrainWork::exact(step_count)
    };
    Ok(InMemoryTrainFixture {
        request,
        authenticated,
        surface,
        work,
    })
}
