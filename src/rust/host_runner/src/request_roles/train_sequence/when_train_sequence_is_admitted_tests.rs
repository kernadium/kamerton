//! Closed cyclic train control grammar, step-count bounds, and one-shot vs session tests.

use super::{TrainWork, admit, is_cyclic, step_count};

// Independent PROTOCOL-001 literals so mutating production constants fails boundary tests.
pub(super) const PROTOCOL_CONTROL_ROLE: &str = "train_sequence_control";
const PROTOCOL_CONTROL_SCHEMA: &str = "kamerton.train-sequence-control/v1";
pub(super) const PROTOCOL_MAXIMUM_PAIRS: usize = 2045;
const PROTOCOL_MAXIMUM_STEPS: usize = 2_147_483_647;
use crate::request_roles::{
    RequestDispatchError,
    train_request::{self, FINAL_OUTPUTS, SHARED_INPUTS},
    train_step_request,
};
use kamerton_configuration::{AdmittedConfiguration, test_support::TRAINING};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, EngineRequestValues,
    OutputDeclaration, parse_json,
};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::error::Error;

pub(super) fn make_artifact(name: &str, digest_char: &str, bytes: usize) -> ArtifactReference {
    let (contract, media) = if name == PROTOCOL_CONTROL_ROLE {
        (ENGINE_PROTOCOL_CONTRACT_ID, "application/json")
    } else if name.starts_with("step_") {
        (
            kamerton_tensorpack::CONTRACT_ID,
            kamerton_tensorpack::MEDIA_TYPE,
        )
    } else {
        let (contract, media, _) = train_step_request::input_role(name).unwrap_or((
            ENGINE_PROTOCOL_CONTRACT_ID,
            "application/json",
            false,
        ));
        (contract, media)
    };
    ArtifactReference::new(
        name.into(),
        contract.into(),
        media.into(),
        name.into(),
        bytes.to_string().into(),
        digest_char.repeat(64).into(),
    )
}

pub(super) fn training_request_with(
    configuration_bytes: &[u8],
    inputs: Vec<ArtifactReference>,
    outputs: Vec<OutputDeclaration>,
) -> Result<EngineRequest, Box<dyn Error>> {
    let admitted = AdmittedConfiguration::admit(
        configuration_bytes,
        configuration_bytes.len() as u64,
        &sha256_hex(configuration_bytes),
    )?;
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: ENGINE_PROTOCOL_CONTRACT_ID.into(),
        request_id: "cyclic-train-roles".into(),
        verb: "train".into(),
        output_directory: "outputs".into(),
        requested_execution: admitted.execution_configuration().to_protocol_execution(),
        allow_substitution: false,
        configuration: parse_json(configuration_bytes)?,
        inputs: inputs.into_boxed_slice(),
        expected_outputs: outputs.into_boxed_slice(),
    }))
}

pub(super) fn valid_outputs() -> Vec<OutputDeclaration> {
    FINAL_OUTPUTS
        .iter()
        .map(|name| {
            let (contract, media) = train_step_request::output_role(name).unwrap_or((
                kamerton_tensorpack::CONTRACT_ID,
                kamerton_tensorpack::MEDIA_TYPE,
            ));
            OutputDeclaration::new(
                (*name).into(),
                contract.into(),
                media.into(),
                format!("outputs/{name}").into(),
            )
        })
        .collect()
}

pub(super) fn exact_step_extents(
    configuration: &AdmittedConfiguration,
) -> Result<(usize, usize), Box<dyn Error>> {
    let (input_extent, target_extent) =
        crate::request_roles::forward_request::input_target_extents(configuration)
            .map_err(|_| "step extents absent")?;
    let target_extent = target_extent.ok_or("target extent absent")?;
    Ok((
        usize::try_from(input_extent)?,
        usize::try_from(target_extent)?,
    ))
}

pub(super) fn training_step_extents() -> Result<(usize, usize), Box<dyn Error>> {
    let admitted =
        AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &sha256_hex(TRAINING))?;
    exact_step_extents(&admitted)
}

pub(super) fn cyclic_inputs_for(
    configuration: &AdmittedConfiguration,
    pairs: &[(&str, &str)],
    control_bytes: Option<&[u8]>,
) -> Result<Vec<ArtifactReference>, Box<dyn Error>> {
    let (input_bytes, target_bytes) = exact_step_extents(configuration)?;
    let mut inputs: Vec<ArtifactReference> = SHARED_INPUTS
        .iter()
        .map(|name| make_artifact(name, "a", 64))
        .collect();
    let control = match control_bytes {
        Some(bytes) => ArtifactReference::new(
            PROTOCOL_CONTROL_ROLE.into(),
            ENGINE_PROTOCOL_CONTRACT_ID.into(),
            "application/json".into(),
            PROTOCOL_CONTROL_ROLE.into(),
            bytes.len().to_string().into(),
            sha256_hex(bytes).into(),
        ),
        None => make_artifact(PROTOCOL_CONTROL_ROLE, "b", 64),
    };
    inputs.push(control);
    for (ordinal, (in_ch, tgt_ch)) in pairs.iter().enumerate() {
        inputs.push(make_artifact(
            &format!("step_{ordinal:08}_input"),
            in_ch,
            input_bytes,
        ));
        inputs.push(make_artifact(
            &format!("step_{ordinal:08}_target"),
            tgt_ch,
            target_bytes,
        ));
    }
    Ok(inputs)
}

pub(super) fn cyclic_inputs(
    pairs: &[(&str, &str)],
    control_bytes: Option<&[u8]>,
) -> Result<Vec<ArtifactReference>, Box<dyn Error>> {
    let admitted =
        AdmittedConfiguration::admit(TRAINING, TRAINING.len() as u64, &sha256_hex(TRAINING))?;
    cyclic_inputs_for(&admitted, pairs, control_bytes)
}

#[rstest]
#[case::exact_k(1, 1)]
#[case::multi_cycle(3, 17)]
#[case::max_pairs(PROTOCOL_MAXIMUM_PAIRS, PROTOCOL_MAXIMUM_PAIRS)]
#[case::max_steps(3, PROTOCOL_MAXIMUM_STEPS)]
fn should_accept_canonical_step_count_within_closed_bounds(
    #[case] pair_count: usize,
    #[case] steps: usize,
) -> Result<(), RequestDispatchError> {
    // Given: canonical RFC 8785 two-field train_sequence_control bytes.
    let payload = format!(r#"{{"schema":"{PROTOCOL_CONTROL_SCHEMA}","step_count":{steps}}}"#);
    // When: TrainWork decodes the scalar allowance against K.
    let work = TrainWork::decode_cyclic(payload.as_bytes(), pair_count)?;
    // Then: scalar limit and positive-prefix finish semantics hold without allocating by limit.
    assert_eq!(work.limit(), steps);
    assert!(work.is_cyclic());
    assert!(!work.permits_finish(0));
    assert!(work.permits_finish(1));
    assert!(work.permits_finish(steps));
    let exact = TrainWork::exact(3);
    assert!(!exact.is_cyclic());
    assert!(!exact.permits_finish(1));
    assert!(exact.permits_finish(3));
    Ok(())
}

#[rstest]
#[case::zero_steps(
    "0",
    1,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::below_k(
    "2",
    3,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::above_max(
    "2147483648",
    1,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::float("2.0", 2, "train step_count must be an integer")]
#[case::boolean("true", 2, "train step_count must be an integer")]
#[case::string("\"2\"", 2, "train step_count must be an integer")]
#[case::negative("-1", 1, "train step_count must be an integer")]
#[case::zero_k(
    "2",
    0,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::excess_k(
    "2046",
    2046,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
fn should_refuse_out_of_domain_step_count_or_k(
    #[case] count: &str,
    #[case] pair_count: usize,
    #[case] expected: &'static str,
) {
    // Given: one adjacent out-of-domain step_count or pair_count value.
    let payload = format!(r#"{{"schema":"{PROTOCOL_CONTROL_SCHEMA}","step_count":{count}}}"#);
    // When: the closed control decoder evaluates the payload.
    let observed = step_count(payload.as_bytes(), pair_count);
    // Then: admission refuses with the exact typed training usage message.
    assert_eq!(
        observed,
        Err(RequestDispatchError::InvalidTrainingRequest(expected))
    );
}

#[rstest]
#[case::invalid_json(b"{", "invalid train sequence control JSON")]
#[case::not_object(b"[]", "train sequence control must be an object")]
#[case::missing_schema(
    br#"{"step_count":2}"#,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::wrong_schema(
    br#"{"schema":"kamerton.forward-sequence-control/v1","step_count":2}"#,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::wrong_key_order(
    br#"{"step_count":2,"schema":"kamerton.train-sequence-control/v1"}"#,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::whitespace(
    br#"{ "schema":"kamerton.train-sequence-control/v1","step_count":2}"#,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::extra_field(
    br#"{"extra":0,"schema":"kamerton.train-sequence-control/v1","step_count":2}"#,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::duplicate_key(
    br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2,"step_count":2}"#,
    "invalid train sequence control JSON"
)]
fn should_refuse_malformed_or_noncanonical_train_control(
    #[case] bytes: &[u8],
    #[case] expected: &'static str,
) {
    // Given: a malformed or noncanonical train_sequence_control JSON payload.
    // When: the cyclic control decoder evaluates the bytes.
    let observed = step_count(bytes, 2);
    // Then: no permissive fallback accepts it and the exact refusal message matches.
    assert_eq!(
        observed,
        Err(RequestDispatchError::InvalidTrainingRequest(expected))
    );
}

#[test]
fn should_admit_cyclic_pairs_in_numeric_order_and_reject_control_on_one_shot_admit()
-> Result<(), Box<dyn Error>> {
    // Given: shuffled cyclic inputs with shared input on distinct target and shared target on distinct input.
    let mut inputs = cyclic_inputs(&[("1", "2"), ("1", "3"), ("4", "2")], None)?;
    inputs.push(make_artifact("parameter_state_report", "e", 32));
    inputs.reverse();
    let request = training_request_with(TRAINING, inputs, valid_outputs())?;
    assert!(is_cyclic(&request));
    // When: session cyclic admission and one-shot admission evaluate the same request.
    let admitted = admit(&request)?;
    let one_shot = train_request::admit(&request);
    // Then: cyclic admission orders pairs numerically while one-shot train refuses train_sequence_control.
    let ordinals: Vec<&str> = admitted.steps.iter().map(|s| s.ordinal.as_str()).collect();
    assert_eq!(ordinals, ["00000000", "00000001", "00000002"]);
    assert_eq!(
        one_shot.err(),
        Some(RequestDispatchError::InvalidTrainingRequest(
            "unknown train shared input role"
        ))
    );
    Ok(())
}

#[test]
fn should_refuse_open_work_limit_mismatch_for_cyclic_and_exact_train_sessions()
-> Result<(), Box<dyn Error>> {
    use super::{TrainAdmissionSurface, admit_open_work_limit};
    use crate::operation_error::OperationFailureClass;
    use std::time::{SystemTime, UNIX_EPOCH};

    // Given: a real cyclic control file declaring step_count=5 over K=2 pairs on disk.
    let control_bytes = br#"{"schema":"kamerton.train-sequence-control/v1","step_count":5}"#;
    let unique = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir = std::env::temp_dir().join(format!("kamerton-train-work-limit-{unique}"));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join(PROTOCOL_CONTROL_ROLE), control_bytes)?;
    let request_path = dir.join("request.json");
    let cyclic = training_request_with(
        TRAINING,
        cyclic_inputs(&[("1", "2"), ("3", "4")], Some(control_bytes))?,
        valid_outputs(),
    )?;
    let exact_inputs = cyclic_inputs(&[("1", "2"), ("3", "4")], None)?
        .into_iter()
        .filter(|input| input.name() != PROTOCOL_CONTROL_ROLE)
        .collect();
    let exact = training_request_with(TRAINING, exact_inputs, valid_outputs())?;

    // When: admit_open_work_limit and admit_for_surface check cyclic and exact sessions without tensor files.
    assert_eq!(
        super::admit_for_surface(&cyclic, TrainAdmissionSurface::OneShot).err(),
        Some(RequestDispatchError::InvalidTrainingRequest(
            "unknown train shared input role"
        ))
    );
    assert!(super::admit_for_surface(&cyclic, TrainAdmissionSurface::Session).is_ok());
    assert!(super::admit_for_surface(&exact, TrainAdmissionSurface::OneShot).is_ok());
    assert!(super::admit_for_surface(&exact, TrainAdmissionSurface::Session).is_ok());
    let mut orphaned_reset = exact.inputs().to_vec();
    orphaned_reset.push(make_artifact("last_reset_event", "f", 32));
    let orphaned_request = training_request_with(TRAINING, orphaned_reset, valid_outputs())?;
    assert_eq!(
        super::admit_for_surface(&orphaned_request, TrainAdmissionSurface::OneShot).err(),
        Some(RequestDispatchError::InvalidTrainingRequest(
            "last_reset_event requires parameter_state_report"
        ))
    );
    let cyclic_ok = admit_open_work_limit(&request_path, &cyclic, 5);
    let cyclic_mismatch = admit_open_work_limit(&request_path, &cyclic, 4);
    let exact_ok = admit_open_work_limit(&request_path, &exact, 2);
    let exact_mismatch = admit_open_work_limit(&request_path, &exact, 3);
    let _ = std::fs::remove_dir_all(&dir);

    // Then: matching limits admit while both cyclic and exact mismatches refuse with Usage.
    assert!(cyclic_ok.is_ok(), "{cyclic_ok:?}");
    assert!(exact_ok.is_ok(), "{exact_ok:?}");
    for refused in [cyclic_mismatch, exact_mismatch] {
        let failure = refused.err().ok_or("limit mismatch must refuse")?;
        assert!(matches!(failure.class, OperationFailureClass::Usage));
        assert_eq!(
            failure.message,
            "OPEN work limit differs from authenticated request"
        );
    }
    Ok(())
}
