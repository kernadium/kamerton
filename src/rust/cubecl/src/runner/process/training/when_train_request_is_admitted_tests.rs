//! Closed train admission: the shared roles, the step-pair grammar and order, the optional roles,
//! the four outputs, and the build-owned HIP route.

use std::error::Error;

use crate::engine::CubeClRuntimeRoute;

use super::parse_request;
use super::request_test_support::{
    OPTIMIZER, PROTOCOL, RequestFixture, SINGLE_BLOCK_MODEL, STATE, TENSORPACK, WORKLOAD,
    build_request,
};
use super::runtime_adapter::require_compiled_route;
use super::train_request::{self, step_role};

const SHARED: [(&str, (&str, &str)); 6] = [
    ("freeze_selection", PROTOCOL),
    (
        "initialization_record",
        ("kamerton:initialization:1.0", "application/json"),
    ),
    ("optimizer_state", STATE),
    ("optimizer_state_tensorpack", TENSORPACK),
    ("parameters", TENSORPACK),
    ("neuron_reset_ledger", STATE),
];
const OUTPUTS: [(&str, (&str, &str)); 4] = [
    ("next_optimizer_state", STATE),
    ("next_optimizer_state_tensorpack", TENSORPACK),
    ("next_parameters", TENSORPACK),
    ("next_neuron_reset_ledger", STATE),
];

/// Declared roles, each with its exact contract and media type.
type Roles = Vec<(String, (&'static str, &'static str))>;
/// An admitted shape's `ordinal:input:target` steps; `None` when refused.
type Outcome = Option<Vec<String>>;

/// One train request with `inputs`, `outputs` and the optimizer and workload sections.
fn request(inputs: &Roles, outputs: &Roles, (optimizer, workload): (&str, &str)) -> String {
    build_request(
        RequestFixture {
            verb: "train",
            request_id: "train-1",
            model: SINGLE_BLOCK_MODEL,
            optimizer,
            workload,
        },
        inputs,
        outputs,
    )
}

/// The shared roles plus the named step roles, as TensorPacks.
fn roles(steps: &[&str]) -> Roles {
    let mut roles = SHARED
        .iter()
        .map(|(role, identity)| ((*role).to_owned(), *identity))
        .collect::<Vec<_>>();
    roles.extend(steps.iter().map(|role| ((*role).to_owned(), TENSORPACK)));
    roles
}

/// Admits one shape and names the outcome: the ordered step ordinals.
fn admit(
    inputs: &Roles,
    outputs: &Roles,
    sections: (&str, &str),
) -> Result<Outcome, Box<dyn Error>> {
    let request = parse_request(request(inputs, outputs, sections).as_bytes())?;
    Ok(train_request::admit(&request).ok().map(|admission| {
        admission
            .steps
            .iter()
            .map(|pair| {
                format!(
                    "{}:{}:{}",
                    pair.ordinal,
                    pair.input.name(),
                    pair.target.name()
                )
            })
            .collect()
    }))
}

#[test]
fn should_admit_only_the_closed_train_shape_when_train_is_requested() -> Result<(), Box<dyn Error>>
{
    // Given: one-step shapes, each optional role, and shapes that each break one rule.
    let pair = ["step_00000000_input", "step_00000000_target"];
    let outputs = OUTPUTS
        .iter()
        .map(|(role, identity)| ((*role).to_owned(), *identity))
        .collect::<Roles>();
    let with = |extra: (&str, (&'static str, &'static str))| {
        let mut inputs = roles(&pair);
        inputs.push((extra.0.to_owned(), extra.1));
        inputs
    };
    let mut mistyped = roles(&pair);
    mistyped[7].1 = PROTOCOL;
    let mut extra_output = outputs.clone();
    extra_output.push(("gradient_snapshot".to_owned(), TENSORPACK));
    let base = (OPTIMIZER, WORKLOAD);
    let shapes: Vec<(Roles, Roles, (&str, &str))> = vec![
        (roles(&pair), outputs.clone(), base),
        (with(("last_reset_event", PROTOCOL)), outputs.clone(), base),
        (
            with(("parameter_state_report", PROTOCOL)),
            outputs.clone(),
            base,
        ),
        (roles(&pair)[1..].to_vec(), outputs.clone(), base),
        (with(("input", TENSORPACK)), outputs.clone(), base),
        (mistyped, outputs.clone(), base),
        (roles(&[]), outputs.clone(), base),
        (roles(&pair)[..7].to_vec(), outputs.clone(), base),
        (
            roles(&["step_00000001_input", "step_00000001_target"]),
            outputs.clone(),
            base,
        ),
        (
            roles(&["step_0000000_input", "step_0000000_target"]),
            outputs.clone(),
            base,
        ),
        (
            roles(&["step_00000000_input", "step_00000001_target"]),
            outputs.clone(),
            base,
        ),
        (
            roles(&["step_0000000a_input", "step_0000000a_target"]),
            outputs.clone(),
            base,
        ),
        (roles(&pair), outputs[..3].to_vec(), base),
        (roles(&pair), extra_output, base),
        (roles(&pair), outputs.clone(), (OPTIMIZER, "null")),
        (roles(&pair), outputs, ("null", WORKLOAD)),
    ];

    // When: each shape is admitted.
    let outcomes = shapes
        .iter()
        .map(|(inputs, outputs, sections)| admit(inputs, outputs, *sections))
        .collect::<Result<Vec<_>, _>>()?;

    // Then: the closed shape is served, valid optional roles pass, and the rest are refused.
    let step = vec!["00000000:step_00000000_input:step_00000000_target".to_owned()];
    let mut expected = vec![Some(step.clone()), None, Some(step)];
    expected.extend(std::iter::repeat_n(None, 13));
    assert_eq!(outcomes, expected);
    Ok(())
}

#[test]
fn should_order_steps_numerically_whatever_the_array_order() -> Result<(), Box<dyn Error>> {
    // Given: three steps declared targets first and in descending ordinal order.
    let steps = [
        "step_00000002_target",
        "step_00000010_target",
        "step_00000001_target",
        "step_00000000_target",
    ];
    let mut inputs = roles(&steps);
    inputs.extend(
        [
            "step_00000010_input",
            "step_00000002_input",
            "step_00000001_input",
            "step_00000000_input",
        ]
        .map(|role| (role.to_owned(), TENSORPACK)),
    );
    let outputs = OUTPUTS
        .iter()
        .map(|(role, identity)| ((*role).to_owned(), *identity))
        .collect::<Roles>();
    let three = inputs
        .iter()
        .filter(|(role, _)| !role.contains("00000010"))
        .cloned()
        .collect::<Roles>();

    // When: the sequence with the gap at 00000003-00000009 and the contiguous one are admitted.
    let gapped = admit(&inputs, &outputs, (OPTIMIZER, WORKLOAD))?;
    let contiguous = admit(&three, &outputs, (OPTIMIZER, WORKLOAD))?;

    // Then: the gap is refused, and the contiguous steps are paired in numeric order.
    assert_eq!(gapped, None);
    let pairs = (0..3)
        .map(|index| format!("{index:08}:step_{index:08}_input:step_{index:08}_target"))
        .collect::<Vec<_>>();
    assert_eq!(contiguous, Some(pairs));
    Ok(())
}

#[test]
fn should_recognize_only_the_eight_digit_step_grammar() {
    // Given: the literal step roles and spellings that differ by one character class or length.
    let names = [
        "step_00000000_input",
        "step_99999999_target",
        "step_0000000_input",
        "step_000000000_input",
        "step_0000000a_input",
        "step_00000000_output",
        "step_00000000_input_",
        "steps_00000000_input",
        "input",
    ];

    // When: each name is classified.
    let classified = names.map(step_role);

    // Then: only the eight-digit input and target spellings are step roles.
    assert_eq!(
        classified,
        [
            Some(("00000000", true)),
            Some(("99999999", false)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ]
    );
}

#[test]
fn should_admit_only_runtime_routes_compiled_into_this_executable() {
    // Given: the sole shipped runtime route, HIP.
    let route = CubeClRuntimeRoute::HipAccelerator;

    // When: train checks that route before any device work.
    let served = require_compiled_route(route).is_ok();

    // Then: the compiled routes are admitted; this is not a physical-device claim.
    assert_eq!(served, cfg!(feature = "hip"));
}

const PROTOCOL_CONTROL_ROLE: &str = "train_sequence_control";
const PROTOCOL_MAXIMUM_CYCLIC_PAIRS: usize = 2045;

fn cyclic_request_json(
    pair_digests: &[(&str, &str)],
    control: Option<(&str, &str)>,
) -> Result<kamerton_contracts::v1::EngineRequest, Box<dyn Error>> {
    use kamerton_contracts::v1::{ArtifactReference, EngineRequest, EngineRequestValues};
    let outputs: Roles = OUTPUTS
        .iter()
        .map(|(role, identity)| ((*role).to_owned(), *identity))
        .collect();
    let template = parse_request(request(&roles(&[]), &outputs, (OPTIMIZER, WORKLOAD)).as_bytes())?;
    let mut inputs = template.inputs().to_vec();
    if let Some((contract, media)) = control {
        inputs.push(ArtifactReference::new(
            PROTOCOL_CONTROL_ROLE.into(),
            contract.into(),
            media.into(),
            format!("{PROTOCOL_CONTROL_ROLE}.json").into(),
            "64".into(),
            super::request_test_support::DIGEST.into(),
        ));
    }
    for (ordinal, (in_hex, tgt_hex)) in pair_digests.iter().enumerate() {
        for (suffix, is_input, hex) in [("input", true, in_hex), ("target", false, tgt_hex)] {
            inputs.push(ArtifactReference::new(
                format!("step_{ordinal:08}_{suffix}").into(),
                TENSORPACK.0.into(),
                TENSORPACK.1.into(),
                format!("{suffix}_{ordinal}.bin").into(),
                super::request_test_support::single_block_step_extent(is_input)
                    .to_string()
                    .into(),
                (*hex).into(),
            ));
        }
    }
    Ok(EngineRequest::new(EngineRequestValues {
        contract_id: template.contract_id().into(),
        request_id: "cyclic-train-1".into(),
        verb: "train".into(),
        output_directory: template.output_directory().into(),
        requested_execution: template.requested_execution().clone(),
        allow_substitution: template.allow_substitution(),
        configuration: template.configuration().clone(),
        inputs: inputs.into_boxed_slice(),
        expected_outputs: template.expected_outputs().into(),
    }))
}

#[test]
fn should_admit_cyclic_session_pairs_and_refuse_control_on_one_shot_train()
-> Result<(), Box<dyn Error>> {
    // Given: a valid cyclic request with two distinct (input, target) pair identities.
    let (d0_in, d0_tgt) = ("1".repeat(64), "2".repeat(64));
    let (d1_in, d1_tgt) = ("3".repeat(64), "4".repeat(64));
    let request = cyclic_request_json(&[(&d0_in, &d0_tgt), (&d1_in, &d1_tgt)], Some(PROTOCOL))?;

    // When: session admission and one-shot admission evaluate the same cyclic request.
    let admitted = train_request::admit_session(&request)?;
    let one_shot = train_request::admit(&request);

    // Then: session admission accepts both ordered pairs while one-shot refuses the control role.
    let ordinals: Vec<&str> = admitted
        .steps
        .iter()
        .map(|pair| pair.ordinal.as_str())
        .collect();
    assert_eq!(ordinals, ["00000000", "00000001"]);
    assert_eq!(
        one_shot.err(),
        Some(super::RequestDispatchError::InvalidTrainingRequest(
            "unknown train shared input role"
        ))
    );
    Ok(())
}

#[rstest::rstest]
#[case::duplicate_pair_identity(
    "duplicate",
    "cyclic train request repeats an (input, target) pair identity"
)]
#[case::excess_pairs("excess", "cyclic train pair count exceeds 2045 bound")]
#[case::bad_control_media("bad_media", "train sequence control contract/media differs")]
fn should_refuse_invalid_cyclic_train_session_admission(
    #[case] defect: &str,
    #[case] expected: &'static str,
) -> Result<(), Box<dyn Error>> {
    // Given: a cyclic train request violating one closed session-admission invariant.
    let request = match defect {
        "duplicate" => {
            let (in_hex, tgt_hex) = ("1".repeat(64), "2".repeat(64));
            cyclic_request_json(&[(&in_hex, &tgt_hex), (&in_hex, &tgt_hex)], Some(PROTOCOL))?
        }
        "excess" => {
            let owned: Vec<(String, String)> = (0..=PROTOCOL_MAXIMUM_CYCLIC_PAIRS)
                .map(|ordinal| {
                    (
                        format!("{ordinal:064x}"),
                        format!("{:064x}", ordinal + 10_000),
                    )
                })
                .collect();
            let refs: Vec<(&str, &str)> = owned
                .iter()
                .map(|(a, b)| (a.as_str(), b.as_str()))
                .collect();
            cyclic_request_json(&refs, Some(PROTOCOL))?
        }
        "bad_media" => {
            let (in_hex, tgt_hex) = ("1".repeat(64), "2".repeat(64));
            cyclic_request_json(&[(&in_hex, &tgt_hex)], Some(TENSORPACK))?
        }
        _ => return Err("unknown defect".into()),
    };

    // When: cyclic session admission evaluates the defective request without file I/O.
    let observed = train_request::admit_session(&request);

    // Then: admission refuses with the exact static usage reason.
    assert_eq!(
        observed.err(),
        Some(super::RequestDispatchError::InvalidTrainingRequest(
            expected
        ))
    );
    Ok(())
}

fn one_shot_train_with_control_request() -> String {
    let pair = ["step_00000000_input", "step_00000000_target"];
    let mut inputs = roles(&pair);
    inputs.push((PROTOCOL_CONTROL_ROLE.to_owned(), PROTOCOL));
    let outputs: Roles = OUTPUTS
        .iter()
        .map(|(role, identity)| ((*role).to_owned(), *identity))
        .collect();
    request(&inputs, &outputs, (OPTIMIZER, WORKLOAD))
}

#[test]
fn should_refuse_train_sequence_control_on_one_shot_surface_and_admit_on_session_surface()
-> Result<(), Box<dyn Error>> {
    // Given: a train request declaring train_sequence_control alongside one valid step pair.
    let request_text = one_shot_train_with_control_request();
    let parsed = parse_request(request_text.as_bytes())?;
    // When: route admission evaluates both the one-shot and framed session surfaces.
    let one_shot = super::request_semantics::validate_for_surface(
        &parsed,
        super::DispatchRoute::Train,
        kamerton_host_runner::request_roles::train_sequence::TrainAdmissionSurface::OneShot,
    );
    let session = super::request_semantics::validate_for_surface(
        &parsed,
        super::DispatchRoute::Train,
        kamerton_host_runner::request_roles::train_sequence::TrainAdmissionSurface::Session,
    );
    // Then: one-shot refuses train_sequence_control as an unknown shared role while session admits.
    assert_eq!(
        one_shot,
        Err(super::RequestDispatchError::InvalidTrainingRequest(
            "unknown train shared input role"
        ))
    );
    assert!(session.is_ok());
    Ok(())
}

#[cfg(feature = "hip")]
#[rstest::rstest]
#[case::missing_step("missing")]
#[case::corrupt_step("corrupt")]
fn should_refuse_one_shot_train_with_control_before_reading_step_files(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    use std::ffi::OsString;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    // Given: a one-shot train request with train_sequence_control and a missing or corrupt step file.
    let request_text = one_shot_train_with_control_request();
    let root = std::env::temp_dir().join(format!(
        "kamerton-cubecl-one-shot-train-{}-{defect}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(root.join("outputs"))?;
    let request_path = root.join("request.json");
    let report_path = root.join("outputs/report.json");
    std::fs::write(&request_path, request_text.as_bytes())?;
    if defect == "corrupt" {
        std::fs::write(root.join("step_00000000_input.bin"), b"corrupt step tensor")?;
    }

    // When: the process entry point runs one-shot `train --request` with no valid tensor files on disk.
    let exit_code = crate::runner::run_process_with_source(
        [
            OsString::from("train"),
            OsString::from("--request"),
            request_path.into_os_string(),
            OsString::from("--report"),
            report_path.clone().into_os_string(),
        ],
        None,
    );

    // Then: route admission refuses with exit 2 usage report before reading any input file (not exit 4).
    assert_eq!(exit_code, 2);
    let report = std::fs::read_to_string(&report_path)?;
    assert!(
        report.contains("\"status\":\"usage_or_configuration_error\"")
            && report.contains("\"exit_code\":2")
            && report.contains("training request is invalid: unknown train shared input role"),
        "{report}"
    );
    std::fs::remove_dir_all(&root)?;
    Ok(())
}
