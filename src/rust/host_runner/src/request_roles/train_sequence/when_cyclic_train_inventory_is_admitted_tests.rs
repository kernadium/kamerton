//! Cyclic train inventory refusal, control authentication ordering, and capture-policy tests.

use super::when_train_sequence_is_admitted_tests::{
    PROTOCOL_CONTROL_ROLE, PROTOCOL_MAXIMUM_PAIRS, cyclic_inputs, exact_step_extents,
    make_artifact, training_request_with, training_step_extents, valid_outputs,
};
use super::{admit, authenticate_session_control};
use crate::{
    operation_error::OperationFailureClass,
    request_roles::{
        RequestDispatchError, envelope, forward_request::capture_policy,
        train_request::SHARED_INPUTS,
    },
};
use kamerton_configuration::{
    AdmittedConfiguration, ConfigurationRecord, serialize_configuration,
    test_support::{TRAINING, model_configuration},
};
use kamerton_contracts::v1::{ArtifactReference, EngineRequest, OutputDeclaration};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{
    error::Error,
    fs,
    sync::atomic::{AtomicU64, Ordering},
};

enum ControlOrSharedDefect {
    MissingControl,
    DuplicateControl,
    BadControlMedia,
    MissingShared,
    DuplicateOptional,
    ForeignRole,
}

enum PairOrOutputDefect {
    RepeatedPair,
    UnpairedStep,
    GapOrdinal,
    ExcessPairs,
    BadOutput,
}

enum InventoryDefect {
    ControlOrShared(ControlOrSharedDefect),
    PairOrOutput(PairOrOutputDefect),
}

enum ControlFixture {
    Valid,
    MissingFile,
    WrongDigest,
    MalformedJson,
}

#[rstest]
#[case::missing_control(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::MissingControl),
    RequestDispatchError::InvalidTrainingRequest(
        "cyclic train session requires train_sequence_control"
    )
)]
#[case::duplicate_control(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::DuplicateControl),
    RequestDispatchError::DuplicateInputName
)]
#[case::bad_control_media(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::BadControlMedia),
    RequestDispatchError::InvalidTrainingRequest("train sequence control contract/media differs")
)]
#[case::repeated_pair(
    InventoryDefect::PairOrOutput(PairOrOutputDefect::RepeatedPair),
    RequestDispatchError::InvalidTrainingRequest(
        "cyclic train request repeats an (input, target) pair identity"
    )
)]
#[case::missing_shared(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::MissingShared),
    RequestDispatchError::InvalidTrainingRequest(
        "train requires each shared state/selection input exactly once"
    )
)]
#[case::duplicate_optional(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::DuplicateOptional),
    RequestDispatchError::DuplicateInputName
)]
#[case::foreign_role(
    InventoryDefect::ControlOrShared(ControlOrSharedDefect::ForeignRole),
    RequestDispatchError::InvalidTrainingRequest("unknown train shared input role")
)]
#[case::unpaired_step(
    InventoryDefect::PairOrOutput(PairOrOutputDefect::UnpairedStep),
    RequestDispatchError::InvalidTrainingRequest("train target pair is incomplete")
)]
#[case::gap_ordinal(
    InventoryDefect::PairOrOutput(PairOrOutputDefect::GapOrdinal),
    RequestDispatchError::InvalidTrainingRequest("train ordinals must be contiguous from zero")
)]
#[case::excess_pairs(
    InventoryDefect::PairOrOutput(PairOrOutputDefect::ExcessPairs),
    RequestDispatchError::InvalidTrainingRequest("cyclic train pair count exceeds 2045 bound")
)]
#[case::bad_output(
    InventoryDefect::PairOrOutput(PairOrOutputDefect::BadOutput),
    RequestDispatchError::InvalidTrainingRequest(
        "train requires exactly four final-state outputs"
    )
)]
fn should_refuse_invalid_cyclic_train_inventory(
    #[case] defect: InventoryDefect,
    #[case] expected: RequestDispatchError,
) -> Result<(), Box<dyn Error>> {
    // Given: one valid cyclic train request with one planted structural or identity defect.
    let mut inputs = cyclic_inputs(&[("1", "2"), ("3", "4")], None)?;
    let mut outputs = valid_outputs();
    match defect {
        InventoryDefect::ControlOrShared(kind) => mutate_control_or_shared(&mut inputs, kind),
        InventoryDefect::PairOrOutput(kind) => {
            mutate_pair_or_output(&mut inputs, &mut outputs, kind)?
        }
    }
    let request = training_request_with(TRAINING, inputs, outputs)?;
    // When: envelope input admission followed by cyclic role admission runs without file I/O.
    let observed = envelope::validate_inputs(&request).and_then(|()| admit(&request));
    // Then: every defect is refused with the exact expected dispatch error.
    assert_eq!(observed.err(), Some(expected));
    Ok(())
}

fn mutate_control_or_shared(inputs: &mut Vec<ArtifactReference>, defect: ControlOrSharedDefect) {
    match defect {
        ControlOrSharedDefect::MissingControl => {
            inputs.retain(|a| a.name() != PROTOCOL_CONTROL_ROLE);
        }
        ControlOrSharedDefect::DuplicateControl => {
            inputs.push(make_artifact(PROTOCOL_CONTROL_ROLE, "c", 64));
        }
        ControlOrSharedDefect::BadControlMedia => {
            for slot in inputs
                .iter_mut()
                .filter(|a| a.name() == PROTOCOL_CONTROL_ROLE)
            {
                *slot = ArtifactReference::new(
                    PROTOCOL_CONTROL_ROLE.into(),
                    kamerton_tensorpack::CONTRACT_ID.into(),
                    kamerton_tensorpack::MEDIA_TYPE.into(),
                    PROTOCOL_CONTROL_ROLE.into(),
                    "64".into(),
                    "b".repeat(64).into(),
                );
            }
        }
        ControlOrSharedDefect::MissingShared => inputs.retain(|a| a.name() != "freeze_selection"),
        ControlOrSharedDefect::DuplicateOptional => {
            inputs.push(make_artifact("parameter_state_report", "e", 32));
            inputs.push(make_artifact("parameter_state_report", "f", 32));
        }
        ControlOrSharedDefect::ForeignRole => inputs.push(make_artifact("input", "9", 64)),
    }
}

fn mutate_pair_or_output(
    inputs: &mut Vec<ArtifactReference>,
    outputs: &mut Vec<OutputDeclaration>,
    defect: PairOrOutputDefect,
) -> Result<(), Box<dyn Error>> {
    let (input_bytes, target_bytes) = training_step_extents()?;
    match defect {
        PairOrOutputDefect::RepeatedPair => {
            *inputs = cyclic_inputs(&[("1", "2"), ("1", "2")], None)?;
        }
        PairOrOutputDefect::UnpairedStep => inputs.retain(|a| a.name() != "step_00000001_target"),
        PairOrOutputDefect::GapOrdinal => {
            inputs.retain(|a| !a.name().starts_with("step_00000001_"));
            inputs.push(make_artifact("step_00000002_input", "5", input_bytes));
            inputs.push(make_artifact("step_00000002_target", "6", target_bytes));
        }
        PairOrOutputDefect::ExcessPairs => {
            *inputs = excess_pair_inputs(input_bytes, target_bytes);
        }
        PairOrOutputDefect::BadOutput => outputs.clear(),
    }
    Ok(())
}

fn excess_pair_inputs(input_bytes: usize, target_bytes: usize) -> Vec<ArtifactReference> {
    let mut inputs: Vec<ArtifactReference> = SHARED_INPUTS
        .iter()
        .map(|name| make_artifact(name, "a", 64))
        .collect();
    inputs.push(make_artifact(PROTOCOL_CONTROL_ROLE, "b", 64));
    for ordinal in 0..=PROTOCOL_MAXIMUM_PAIRS {
        let hex = format!("{ordinal:064x}");
        for (suffix, path, byte_count) in [
            ("input", "in", input_bytes),
            ("target", "tgt", target_bytes),
        ] {
            inputs.push(ArtifactReference::new(
                format!("step_{ordinal:08}_{suffix}").into(),
                kamerton_tensorpack::CONTRACT_ID.into(),
                kamerton_tensorpack::MEDIA_TYPE.into(),
                path.into(),
                byte_count.to_string().into(),
                hex.clone().into(),
            ));
        }
    }
    inputs
}

#[rstest]
#[case::valid(ControlFixture::Valid)]
#[case::missing_file(ControlFixture::MissingFile)]
#[case::wrong_digest(ControlFixture::WrongDigest)]
#[case::malformed_json(ControlFixture::MalformedJson)]
fn should_authenticate_train_control_before_materializing_tensors(
    #[case] fixture: ControlFixture,
) -> Result<(), Box<dyn Error>> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    // Given: corrupt parameter and step files exist on disk alongside one control fixture state.
    let root = std::env::temp_dir().join(format!(
        "kamerton-train-control-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir(&root)?;
    let bytes: &[u8] = match fixture {
        ControlFixture::MalformedJson => b"{",
        _ => br#"{"schema":"kamerton.train-sequence-control/v1","step_count":9}"#,
    };
    if !matches!(fixture, ControlFixture::MissingFile) {
        fs::write(root.join(PROTOCOL_CONTROL_ROLE), bytes)?;
    }
    fs::write(root.join("parameters"), b"corrupt parameters")?;
    fs::write(root.join("step_00000000_input"), b"corrupt step tensor")?;
    let mut inputs = cyclic_inputs(&[("1", "2"), ("3", "4")], Some(bytes))?;
    if matches!(fixture, ControlFixture::WrongDigest)
        && let Some(slot) = inputs
            .iter_mut()
            .find(|a| a.name() == PROTOCOL_CONTROL_ROLE)
    {
        *slot = make_artifact(PROTOCOL_CONTROL_ROLE, "0", bytes.len());
    }
    let request = training_request_with(TRAINING, inputs, valid_outputs())?;
    // When: session control authentication runs prior to numerical input loading.
    let observed = authenticate_session_control(&root.join("request.json"), &request);
    fs::remove_dir_all(&root)?;
    // Then: valid returns 9, byte/file errors return I/O, malformed authenticated JSON returns Usage.
    match fixture {
        ControlFixture::Valid => assert_eq!(observed.map_err(|e| format!("{e:?}"))?, 9),
        ControlFixture::MalformedJson => {
            let failure = observed.err().ok_or("malformed control must refuse")?;
            assert!(matches!(failure.class, OperationFailureClass::Usage));
            assert_eq!(
                failure.message,
                "training request is invalid: invalid train sequence control JSON"
            );
        }
        ControlFixture::MissingFile | ControlFixture::WrongDigest => {
            let failure = observed.err().ok_or("invalid control must refuse")?;
            assert!(matches!(failure.class, OperationFailureClass::Io));
            assert_eq!(failure.message, "train control authentication failed");
        }
    }
    Ok(())
}

#[test]
fn should_refuse_authenticate_session_control_when_verb_or_control_is_absent()
-> Result<(), Box<dyn Error>> {
    // Given: a non-cyclic train request lacking train_sequence_control.
    let mut inputs = cyclic_inputs(&[("1", "2")], None)?;
    inputs.retain(|a| a.name() != PROTOCOL_CONTROL_ROLE);
    let request = training_request_with(TRAINING, inputs, valid_outputs())?;
    // When: cyclic session control authentication is called on it.
    let failure = authenticate_session_control(std::path::Path::new("request.json"), &request)
        .err()
        .ok_or("non-cyclic request must refuse")?;
    // Then: usage refusal occurs before any file I/O.
    assert!(matches!(failure.class, OperationFailureClass::Usage));
    assert_eq!(
        failure.message,
        "training request is invalid: cyclic train session requires train_sequence_control"
    );
    Ok(())
}

fn find_input<'a>(
    request: &'a EngineRequest,
    name: &str,
) -> Result<&'a ArtifactReference, Box<dyn Error>> {
    request
        .inputs()
        .iter()
        .find(|item| item.name() == name)
        .ok_or_else(|| format!("{name} absent").into())
}

fn assert_oversized_step_refused_with_fallback_cap(
    n1_config: &[u8],
    request: &EngineRequest,
) -> Result<(), Box<dyn Error>> {
    let mut oversized_inputs = request.inputs().to_vec();
    for slot in &mut oversized_inputs {
        if slot.name() == "step_00000000_input" {
            *slot = make_artifact("step_00000000_input", "9", 16 * 1024 * 1024 + 1);
        }
    }
    let oversized_request = training_request_with(n1_config, oversized_inputs, valid_outputs())?;
    assert_eq!(
        admit(&oversized_request).err(),
        Some(RequestDispatchError::InvalidTrainingRequest(
            super::step_budget::STEP_BYTE_COUNT_DIFFERS
        ))
    );
    let fallback_policy = capture_policy(&oversized_request).map_err(|_| "fallback policy")?;
    assert_eq!(
        fallback_policy.maximum(find_input(&oversized_request, "step_00000000_input")?),
        16 * 1024 * 1024
    );
    Ok(())
}

#[test]
fn should_admit_large_parameter_capture_policy_and_bound_step_tensors_for_train_requests()
-> Result<(), Box<dyn Error>> {
    // Given: a Network-1 sized cyclic train request whose parameters exceed the 16 MiB default cap.
    let base =
        AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &sha256_hex(TRAINING))?;
    let n1_model = model_configuration(32, 512, 1376, 4, 1, false)?;
    let n1_config = serialize_configuration(&ConfigurationRecord::new(
        n1_model,
        base.optimizer_configuration().copied(),
        base.execution_configuration().clone(),
        base.workload_configuration().copied(),
    ))?;
    let n1_admitted =
        AdmittedConfiguration::admit(&n1_config, n1_config.len() as u64, &sha256_hex(&n1_config))?;
    let (step_input_bytes, step_target_bytes) = exact_step_extents(&n1_admitted)?;
    let step_input_payload = vec![0_u8; step_input_bytes];
    let step_target_payload = vec![0_u8; step_target_bytes];
    let payload = vec![0_u8; 16 * 1024 * 1024 + 1];
    let control = br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2}"#;
    let small: &[(&str, &[u8])] = &[
        ("optimizer_state", b"{}"),
        ("optimizer_state_tensorpack", b"o"),
        ("neuron_reset_ledger", b"{}"),
        ("initialization_record", b"{}"),
        ("freeze_selection", b"{}"),
        (PROTOCOL_CONTROL_ROLE, control),
        ("step_00000000_input", step_input_payload.as_slice()),
        ("step_00000000_target", step_target_payload.as_slice()),
    ];
    let mut supplied = vec![("parameters", payload.as_slice())];
    supplied.extend_from_slice(small);
    let inputs: Vec<ArtifactReference> = supplied
        .iter()
        .map(|(name, bytes)| {
            let base = make_artifact(name, "a", bytes.len());
            ArtifactReference::new(
                base.name().into(),
                base.contract_id().into(),
                base.media_type().into(),
                base.path().into(),
                bytes.len().to_string().into(),
                sha256_hex(bytes).into(),
            )
        })
        .collect();
    let request = training_request_with(&n1_config, inputs, valid_outputs())?;
    // When: default capture versus the cyclic-train shape capture policy authenticate parameters.
    let policy = capture_policy(&request).map_err(|_| "cyclic train capture policy refused")?;
    assert!(policy.maximum(&request.inputs()[0]) >= 33_896_832);
    assert_eq!(
        policy.maximum(find_input(&request, "step_00000000_input")?),
        16 * 1024 * 1024
    );
    assert_eq!(
        policy.maximum(find_input(&request, "step_00000000_target")?),
        16 * 1024 * 1024
    );
    let roles = ["parameters"];
    assert!(matches!(
        kamerton_runner_support::authenticate_memory_inputs(&request, &supplied, &roles),
        Err(kamerton_runner_support::ArtifactAuthenticationError)
    ));
    let captured = kamerton_runner_support::authenticate_memory_inputs_with_policy(
        &request, &supplied, &roles, &policy,
    )
    .map_err(|_| "cyclic train large parameters refused")?;
    // Then: parameters use the shape-derived cap while non-exact oversized step declarations refuse.
    assert_eq!(captured.bytes("parameters"), Some(payload.as_slice()));
    assert_oversized_step_refused_with_fallback_cap(&n1_config, &request)
}

#[rstest]
#[case::cyclic_64gib(true, 16 * 1024 * 1024)]
#[case::one_shot_64gib(false, 16 * 1024 * 1024)]
#[case::cyclic_short(true, 1)]
#[case::one_shot_short(false, 1)]
fn should_refuse_inflated_64gib_and_non_exact_step_bytes_before_capture(
    #[case] cyclic: bool,
    #[case] declared_bytes: u64,
) -> Result<(), Box<dyn Error>> {
    use super::{TrainAdmissionSurface, admit_for_surface, step_budget};

    // Given: K = 2045 declared pairs with nonexistent step files declaring non-exact byte counts
    // (including 16 MiB each ~= 64 GiB total regardless of host RAM or wasm32).
    let mut inputs: Vec<ArtifactReference> = SHARED_INPUTS
        .iter()
        .map(|name| make_artifact(name, "a", 64))
        .collect();
    if cyclic {
        inputs.push(make_artifact(PROTOCOL_CONTROL_ROLE, "b", 64));
    }
    for ordinal in 0..PROTOCOL_MAXIMUM_PAIRS {
        let hex = format!("{ordinal:064x}");
        for (suffix, path) in [("input", "missing-in"), ("target", "missing-tgt")] {
            inputs.push(ArtifactReference::new(
                format!("step_{ordinal:08}_{suffix}").into(),
                kamerton_tensorpack::CONTRACT_ID.into(),
                kamerton_tensorpack::MEDIA_TYPE.into(),
                path.into(),
                declared_bytes.to_string().into(),
                hex.clone().into(),
            ));
        }
    }
    let request = training_request_with(TRAINING, inputs, valid_outputs())?;
    let surface = if cyclic {
        TrainAdmissionSurface::Session
    } else {
        TrainAdmissionSurface::OneShot
    };

    // When: route admission evaluates the request before any file is opened.
    let observed = admit_for_surface(&request, surface);

    // Then: any step byte count other than the exact shape-derived extent refuses as usage.
    assert_eq!(
        observed.err(),
        Some(RequestDispatchError::InvalidTrainingRequest(
            step_budget::STEP_BYTE_COUNT_DIFFERS
        ))
    );
    Ok(())
}
