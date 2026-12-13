//! Real initialized HIP training owners share ordinary and split-prefix publication controls.

use super::super::{
    process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION},
    training_chain::COHORT_COUNT,
};
use super::{StatePaths, TrainingChain, optimizer, pack};
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{field, string},
};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_completed_runs, assert_failed_prefix,
    assert_prepublication_refusal, assert_terminal_refusal, assert_uneven_prefix,
};
use std::{error::Error, path::Path};

const COMPILED_SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/source-binding.json"));
const LABEL: usize = 1;
const REPORT: &str = "outputs/sequence-1-report.json";

fn session_case(root: &Path) -> SessionCase<'_> {
    SessionCase {
        verb: "train",
        binary: Path::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_cubecl")),
        root,
        source: COMPILED_SOURCE,
        output: Path::new("outputs/sequence-1-next_parameters.bin"),
        report: Path::new(REPORT),
    }
}

#[derive(Clone, Copy)]
enum FailureInjection {
    Clean,
    OverflowOnSecondBatch,
}

#[derive(Clone, Copy)]
struct SessionFixtureSpec {
    bfloat16: bool,
    hybrid: bool,
    frozen: bool,
    count: usize,
    failure: FailureInjection,
}

fn fixture(spec: SessionFixtureSpec) -> Result<TrainingChain, Box<dyn Error>> {
    let late_failure = matches!(spec.failure, FailureInjection::OverflowOnSecondBatch);
    let variant = if spec.hybrid {
        "hybrid_blockwise_adamw8bit"
    } else {
        "adamw32"
    };
    let execution = if spec.bfloat16 {
        BFLOAT16_REQUESTED_EXECUTION
    } else {
        REQUESTED_EXECUTION
    };
    let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
    let mut batches = Vec::new();
    for ordinal in 0..spec.count {
        let input = format!("session-input-{ordinal}.bin");
        let target = format!("session-target-{ordinal}.bin");
        chain
            .directory
            .write(&input, &pack("input", &[ordinal as f32 + 0.75, -0.5])?)?;
        let values = if late_failure && ordinal == 1 {
            [f32::MAX; 2]
        } else {
            [-0.25, ordinal as f32 * 0.125]
        };
        chain.directory.write(&target, &pack("target", &values)?)?;
        batches.push((input, target));
    }
    let batches = batches
        .iter()
        .map(|(input, target)| (input.as_str(), target.as_str()))
        .collect::<Vec<_>>();
    let frozen = if spec.frozen {
        (0..COHORT_COUNT).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let request =
        chain.prepare_train_batches(LABEL, &StatePaths::initial(), (&batches, &frozen), &[])?;
    let canonical = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    chain.directory.write("request.json", &canonical)?;
    Ok(chain)
}

fn source_configuration(chain: &TrainingChain) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let descriptor = parse_json(&chain.read(&StatePaths::initial().optimizer_state)?)?;
    Ok(field(&descriptor, "configuration_sha256").ok_or("initial configuration absent")?)
}

fn provenance(chain: &TrainingChain) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    Ok(
        field(&parse_json(chain.report(REPORT)?.as_bytes())?, "provenance")
            .ok_or("provenance absent")?,
    )
}

fn state_paths() -> [String; 4] {
    let paths = StatePaths::sequence(LABEL);
    [
        paths.parameters,
        paths.optimizer_state,
        paths.optimizer_state_tensorpack,
        paths.neuron_reset_ledger,
    ]
}

fn require_failure(
    chain: &TrainingChain,
    expected_source: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        field(&provenance(chain)?, "source_state_configuration_sha256"),
        Some(expected_source)
    );
    for path in state_paths() {
        assert!(!chain.directory.exists(&path));
    }
    Ok(())
}

#[rstest::rstest]
#[case::binary32_adamw(false, false, false)]
#[case::bfloat16_adamw(true, false, false)]
#[case::binary32_hybrid(false, true, false)]
#[case::bfloat16_hybrid(true, true, false)]
#[case::all_frozen(true, true, true)]
fn should_preserve_actual_hip_training_state_across_uneven_chunks(
    #[case] bfloat16: bool,
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: independent real initialization, identical original seven-pair requests and HIP route.
    let spec = SessionFixtureSpec {
        bfloat16,
        hybrid,
        frozen,
        count: 7,
        failure: FailureInjection::Clean,
    };
    let ordinary = fixture(spec)?;
    let session = fixture(spec)?;
    let request = ordinary.read("request.json")?;
    let output =
        ordinary
            .directory
            .run_reporting("train", std::str::from_utf8(&request)?, REPORT)?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let root = session.directory.path("");
    // When: ordinary training and framed 1/2/1/3 complete the same contiguous original pairs.
    assert_uneven_prefix(
        session_case(&root),
        &ordinary
            .directory
            .path(&StatePaths::sequence(LABEL).parameters),
    )?;
    // Then: all final state bytes and complete lineage agree; no intermediate snapshot was published.
    for path in state_paths() {
        assert_eq!(ordinary.read(&path)?, session.read(&path)?);
    }
    assert_eq!(provenance(&ordinary)?, provenance(&session)?);
    assert_eq!(
        field(&provenance(&session)?, "source_state_configuration_sha256"),
        Some(source_configuration(&session)?)
    );
    Ok(())
}

kamerton_runner_support::terminal_refusal_cases! {
    fn should_retire_training_on_invalid_hip_session_terminal_controls(
        #[case] fault: &str,
        #[case] exit: i32,
    ) -> Result<(), Box<dyn Error>> {
        // Given: one admitted actual HIP optimizer lineage with three original pairs.
        let chain = fixture(SessionFixtureSpec {
            bfloat16: true,
            hybrid: true,
            frozen: false,
            count: 3,
            failure: FailureInjection::Clean,
        })?;
        let root = chain.directory.path("");
        // When: the real child receives a malformed terminal control.
        assert_terminal_refusal(session_case(&root), fault, exit)?;
        // Then: original source metadata survives but none of the four final artifacts exists.
        require_failure(&chain, source_configuration(&chain)?)
    }
}

#[rstest::rstest]
#[case::pre_auth("opening")]
#[case::ready_reader("ready_reader")]
#[case::run_reader("run_reader")]
fn should_retain_only_authenticated_source_on_hip_training_transport_refusal(
    #[case] phase: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: an actual init source, optionally corrupted after its declaration was bound.
    let chain = fixture(SessionFixtureSpec {
        bfloat16: false,
        hybrid: false,
        frozen: false,
        count: 3,
        failure: FailureInjection::Clean,
    })?;
    let expected = if phase == "opening" {
        chain.directory.write(
            &StatePaths::initial().parameters,
            b"corrupt authenticated source",
        )?;
        ProtocolJsonValue::Null
    } else {
        source_configuration(&chain)?
    };
    let root = chain.directory.path("");
    // When: OPEN authentication or the prepared READY/RUN response fails at the actual pipe boundary.
    assert_prepublication_refusal(session_case(&root), phase, 4)?;
    // Then: source-null before admission remains distinct from cached source after native admission.
    require_failure(&chain, expected)
}

#[test]
fn should_retire_actual_hip_training_after_late_numerical_failure() -> Result<(), Box<dyn Error>> {
    // Given: finite target values overflow only in the second original MSE pair.
    let chain = fixture(SessionFixtureSpec {
        bfloat16: false,
        hybrid: false,
        frozen: false,
        count: 3,
        failure: FailureInjection::OverflowOnSecondBatch,
    })?;
    let root = chain.directory.path("");
    // When: one native update is acknowledged before the later numerical refusal.
    assert_failed_prefix(session_case(&root), 3)?;
    // Then: no partial final state or later work can publish, and original source metadata survives.
    require_failure(&chain, source_configuration(&chain)?)
}

#[test]
fn should_preserve_committed_hip_training_after_terminal_transport_failure()
-> Result<(), Box<dyn Error>> {
    // Given: all actual HIP training work can complete before the FINISHED response.
    let chain = fixture(SessionFixtureSpec {
        bfloat16: true,
        hybrid: true,
        frozen: false,
        count: 3,
        failure: FailureInjection::Clean,
    })?;
    let root = chain.directory.path("");
    // When: FINISHED alone hits a closed response pipe after final publication.
    assert_closed_response(session_case(&root))?;
    // Then: every final artifact and successful lineage remain committed unchanged.
    for path in state_paths() {
        assert!(!chain.read(&path)?.is_empty());
    }
    let report = parse_json(chain.report(REPORT)?.as_bytes())?;
    assert_eq!(field(&report, "status"), Some(string("success")));
    assert_eq!(
        field(&provenance(&chain)?, "source_state_configuration_sha256"),
        Some(source_configuration(&chain)?)
    );
    Ok(())
}

struct HipCyclicChains {
    ordinary: TrainingChain,
    session: TrainingChain,
    canonical_request: Vec<u8>,
}

fn prepare_unrolled_and_cyclic_hip_chains() -> Result<HipCyclicChains, Box<dyn Error>> {
    let ordinary = TrainingChain::initialized_in(
        &optimizer("hybrid_blockwise_adamw8bit"),
        BFLOAT16_REQUESTED_EXECUTION,
    )?;
    let session = TrainingChain::initialized_in(
        &optimizer("hybrid_blockwise_adamw8bit"),
        BFLOAT16_REQUESTED_EXECUTION,
    )?;
    let pair_inputs = [[0.75_f32, -0.5], [1.75, -0.5]];
    let pair_targets = [[-0.25_f32, 0.0], [-0.25, 0.125]];
    for chain in [&ordinary, &session] {
        for ordinal in 0..2_usize {
            chain.directory.write(
                &format!("cyclic-in-{ordinal}.bin"),
                &pack("input", &pair_inputs[ordinal])?,
            )?;
            chain.directory.write(
                &format!("cyclic-tgt-{ordinal}.bin"),
                &pack("target", &pair_targets[ordinal])?,
            )?;
        }
    }
    let cyclic_batches = [
        ("cyclic-in-0.bin", "cyclic-tgt-0.bin"),
        ("cyclic-in-1.bin", "cyclic-tgt-1.bin"),
    ];
    let unrolled_refs = [
        cyclic_batches[0],
        cyclic_batches[1],
        cyclic_batches[0],
        cyclic_batches[1],
        cyclic_batches[0],
        cyclic_batches[1],
    ];
    let ordinary_request = ordinary.prepare_train_batches(
        LABEL,
        &StatePaths::initial(),
        (&unrolled_refs, &[]),
        &[],
    )?;
    let ordinary_out = ordinary
        .directory
        .run_reporting("train", &ordinary_request, REPORT)?;
    assert_eq!(ordinary_out.status.code(), Some(0), "{ordinary_out:?}");

    session.directory.write(
        "train_sequence_control.json",
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#,
    )?;
    let cyclic_request = session.prepare_train_batches(
        LABEL,
        &StatePaths::initial(),
        (&cyclic_batches, &[]),
        &[(
            "train_sequence_control",
            "train_sequence_control.json".into(),
        )],
    )?;
    let canonical_request = canonicalize_protocol_json(&parse_json(cyclic_request.as_bytes())?)?;
    session
        .directory
        .write("request.json", &canonical_request)?;
    Ok(HipCyclicChains {
        ordinary,
        session,
        canonical_request,
    })
}

#[test]
fn should_match_unrolled_hip_training_when_cyclic_session_wraps_and_finishes_prefix()
-> Result<(), Box<dyn Error>> {
    // Given: K=2 distinct pairs, an unrolled 6-step ordinary train finishing on non-zero pair 1,
    // and a cyclic L=2^31-1 session.
    let chains = prepare_unrolled_and_cyclic_hip_chains()?;

    // When: one-shot refuses train_sequence_control, while --session runs [1, 2, 3] and FINISHes.
    let one_shot = chains.session.directory.run_reporting(
        "train",
        std::str::from_utf8(&chains.canonical_request)?,
        "outputs/one-shot-report.json",
    )?;
    assert_eq!(one_shot.status.code(), Some(2), "{one_shot:?}");
    let one_shot_report = chains.session.report("outputs/one-shot-report.json")?;
    assert!(
        one_shot_report.contains("\"status\":\"usage_or_configuration_error\"")
            && one_shot_report.contains("unknown train shared input role"),
        "{one_shot_report}"
    );
    for path in state_paths() {
        assert!(!chains.session.directory.path(&path).exists());
    }
    let root = chains.session.directory.path("");
    assert_completed_runs(
        session_case(&root),
        &chains
            .ordinary
            .directory
            .path(&StatePaths::sequence(LABEL).parameters),
        2_147_483_647,
        &[1, 2, 3],
    )?;

    // Then: all four final artifacts match bit-for-bit and provenance holds 1 final step at pair 1.
    for path in state_paths() {
        assert_eq!(chains.ordinary.read(&path)?, chains.session.read(&path)?);
    }
    let prov = provenance(&chains.session)?;
    let Some(ProtocolJsonValue::Array(steps)) = field(&prov, "train_steps") else {
        return Err("train_steps absent".into());
    };
    assert_eq!(steps.len(), 1);
    assert_eq!(field(&steps[0], "step_ordinal"), Some(string("00000001")));
    let decoded = kamerton_contracts::v1::SuccessfulProducerReport::decode(
        chains.session.report(REPORT)?.as_bytes(),
    )
    .map_err(|error| format!("{error:?}"))?;
    let after = kamerton_contracts::v1::validate_update_provenance(&decoded)
        .map_err(|error| format!("{error:?}"))?;
    assert_eq!(after.string_member("update_count"), Some("6"));
    Ok(())
}

fn prepare_control_chain(
    pair_count: usize,
    control: &[u8],
) -> Result<(TrainingChain, Vec<u8>), Box<dyn Error>> {
    let chain = TrainingChain::initialized_in(
        &optimizer("hybrid_blockwise_adamw8bit"),
        BFLOAT16_REQUESTED_EXECUTION,
    )?;
    let all_pairs = [
        (
            "cyclic-in-0.bin",
            [0.75, -0.5],
            "cyclic-tgt-0.bin",
            [-0.25, 0.0],
        ),
        (
            "cyclic-in-1.bin",
            [1.75, -0.5],
            "cyclic-tgt-1.bin",
            [-0.25, 0.125],
        ),
    ];
    let mut batches = Vec::with_capacity(pair_count);
    for (in_name, in_vals, tgt_name, tgt_vals) in &all_pairs[..pair_count] {
        chain.directory.write(in_name, &pack("input", in_vals)?)?;
        chain
            .directory
            .write(tgt_name, &pack("target", tgt_vals)?)?;
        batches.push((*in_name, *tgt_name));
    }
    chain
        .directory
        .write("train_sequence_control.json", control)?;
    let request = chain.prepare_train_batches(
        LABEL,
        &StatePaths::initial(),
        (&batches, &[]),
        &[(
            "train_sequence_control",
            "train_sequence_control.json".into(),
        )],
    )?;
    let canonical = canonicalize_protocol_json(&parse_json(request.as_bytes())?)?;
    Ok((chain, canonical))
}

#[test]
fn should_refuse_invalid_cyclic_control_before_reading_corrupt_step_tensors()
-> Result<(), Box<dyn Error>> {
    // Given: a cyclic HIP train session with a bad control schema alongside a corrupt step tensor.
    let (chain, canonical) = prepare_control_chain(2, br#"{"schema":"wrong","step_count":3}"#)?;
    chain.directory.write("request.json", &canonical)?;
    chain
        .directory
        .write("cyclic-in-0.bin", b"corrupt step tensor")?;

    // When: OPEN evaluates the cyclic session before reading any step tensor.
    let root = chain.directory.path("");
    assert_prepublication_refusal(session_case(&root), "opening", 2)?;

    // Then: exit 2 usage refusal reports the exact control error, null source, and zero outputs.
    let report = chain.report(REPORT)?;
    assert!(
        report
            .contains("train control requires canonical schema and K <= step_count <= 2147483647"),
        "{report}"
    );
    require_failure(&chain, ProtocolJsonValue::Null)
}

#[rstest::rstest]
#[case::missing_step("missing")]
#[case::corrupt_step("corrupt")]
fn should_refuse_one_shot_train_with_control_before_reading_step_files(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a one-shot HIP train request carrying train_sequence_control with a missing or corrupt step file.
    let (chain, canonical) = prepare_control_chain(
        1,
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":3}"#,
    )?;
    if defect == "missing" {
        std::fs::remove_file(chain.directory.path("cyclic-in-0.bin"))?;
    } else {
        chain
            .directory
            .write("cyclic-in-0.bin", b"corrupt step tensor")?;
    }

    // When: one-shot `train --request` runs without reading step artifacts first.
    let one_shot = chain.directory.run_reporting(
        "train",
        std::str::from_utf8(&canonical)?,
        "outputs/one-shot-report.json",
    )?;

    // Then: route admission refuses with exit 2 usage error before any tensor I/O.
    assert_eq!(one_shot.status.code(), Some(2), "{one_shot:?}");
    let one_shot_report = chain.report("outputs/one-shot-report.json")?;
    assert!(
        one_shot_report.contains("\"status\":\"usage_or_configuration_error\"")
            && one_shot_report.contains("unknown train shared input role"),
        "{one_shot_report}"
    );
    for path in state_paths() {
        assert!(!chain.directory.path(&path).exists());
    }
    Ok(())
}
