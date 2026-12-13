//! Real native sessions share the Rust family's pipe controls, with optimized-owned fixtures.

#[path = "when_ordinary_sessions_are_published/cyclic_training.rs"]
mod cyclic_training;

use crate::fixture::{FINAL, Fixture, Result, Run, pack, training_inputs};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json, snapshot_json::field};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_completed_prefix, assert_failed_prefix,
    assert_terminal_refusal, assert_uneven_prefix,
};
use std::{fs, path::Path, process::Command};

const COMPILED_SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/source-binding.json"));

fn session_case(root: &Path) -> SessionCase<'_> {
    SessionCase {
        verb: "forward",
        binary: Path::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized")),
        root,
        source: COMPILED_SOURCE,
        output: Path::new("outputs/output"),
        report: Path::new("outputs/report.json"),
    }
}

fn sequence(
    fixture: &Fixture,
    label: &str,
    parameters: Vec<u8>,
    count: usize,
) -> Result<std::path::PathBuf> {
    fixture.write_request(label, "forward", fixture.prediction_configuration()?, vec![
        ("parameters", parameters),
        ("forward_sequence_control", format!("{{\"forward_count\":{count},\"schema\":\"kamerton.forward-sequence-control/v1\"}}").into_bytes()),
        ("step_00000000_input", pack("input", &[0.25, -0.5, 0.75, 1.0])?),
        ("step_00000001_input", pack("input", &[-0.5, 0.75, 1.0, -0.25])?),
        ("step_00000002_input", pack("input", &[1.0, -0.25, 0.5, -0.75])?),
    ], &["output"], None)
}

#[test]
fn should_preserve_absolute_input_cursor_when_short_uneven_runs_finish() -> Result<()> {
    // Given: the ordinary K=3/N=7 request and the optimized engine's own authenticated state.
    let fixture = Fixture::new(true, false)?;
    let initialized = fixture.initialize()?;
    let weights = initialized.output("initial_parameters")?;
    let ordinary_root = sequence(&fixture, "finite", weights.clone(), 7)?;
    run_forward(&ordinary_root)?;
    let root = sequence(&fixture, "session", weights, 7)?;

    // When: the real child runs the shared uneven-prefix and final-publication controls.
    // Then: every ACK and output is checked against this engine's ordinary process result.
    assert_uneven_prefix(session_case(&root), &ordinary_root.join("outputs/output"))
}

fn run_forward(root: &Path) -> Result<()> {
    let ordinary = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
        .args(["forward", "--request"])
        .arg(root.join("request.json"))
        .arg("--report")
        .arg(root.join("outputs/report.json"))
        .output()?;
    assert!(ordinary.status.success(), "{ordinary:?}");
    Ok(())
}

#[rstest::rstest]
#[case::partial_maximum(7)]
#[case::safety_maximum(2_147_483_647)]
fn should_publish_actual_prefix_below_k_when_forward_open_declares_a_maximum(
    #[case] maximum: usize,
) -> Result<()> {
    // Given: identical admitted weights and an independent ordinary first-input prediction.
    let fixture = Fixture::new(true, false)?;
    let initialized = fixture.initialize()?;
    let weights = initialized.output("initial_parameters")?;
    let ordinary = fixture.write_request(
        "prefix-ordinary",
        "forward",
        fixture.prediction_configuration()?,
        vec![
            ("parameters", weights.clone()),
            ("input", pack("input", &[0.25, -0.5, 0.75, 1.0])?),
        ],
        &["output"],
        None,
    )?;
    run_forward(&ordinary)?;
    let root = sequence(&fixture, "prefix-session", weights, maximum)?;
    // When: OPEN admits K=3 and a scalar maximum, RUN completes one, then FINISH arrives.
    // Then: no maximum-sized work occurs, actual count is one and output equals ordinary execution.
    assert_completed_prefix(
        session_case(&root),
        &ordinary.join("outputs/output"),
        maximum,
        1,
    )
}

kamerton_runner_support::terminal_refusal_cases! {
    fn should_refuse_invalid_terminal_controls_without_publishing_output(
        #[case] fault: &str,
        #[case] exit: i32,
    ) -> Result<()> {
        // Given: the optimized engine's authored finite prediction request.
        let fixture = Fixture::new(true, false)?;
        let initialized = fixture.initialize()?;
        let root = sequence(
            &fixture,
            fault,
            initialized.output("initial_parameters")?,
            3,
        )?;
        // When: the shared pipe control sends the named terminal violation.
        // Then: the actual child must retain only its ordinary failure report.
        assert_terminal_refusal(session_case(&root), fault, exit)
    }
}

#[test]
fn should_preserve_committed_report_when_finished_response_pipe_is_closed() -> Result<()> {
    // Given: the optimized engine's real finite request and registered compiled source.
    let fixture = Fixture::new(true, false)?;
    let initialized = fixture.initialize()?;
    let root = sequence(
        &fixture,
        "closed_response",
        initialized.output("initial_parameters")?,
        3,
    )?;
    // When: the shared control closes the response pipe after the final RUN acknowledgement.
    // Then: its report/output checks prove the committed success is never replaced.
    assert_closed_response(session_case(&root))
}

const TRAIN_PAIRS: [(&str, &str); 7] = [
    ("step_00000000_input", "step_00000000_target"),
    ("step_00000001_input", "step_00000001_target"),
    ("step_00000002_input", "step_00000002_target"),
    ("step_00000003_input", "step_00000003_target"),
    ("step_00000004_input", "step_00000004_target"),
    ("step_00000005_input", "step_00000005_target"),
    ("step_00000006_input", "step_00000006_target"),
];

fn training_sequence(
    fixture: &Fixture,
    initial: &Run,
    label: &str,
    count: usize,
    failing_second: bool,
    frozen: bool,
) -> Result<std::path::PathBuf> {
    let mut inputs = training_inputs(initial)?;
    inputs.retain(|(name, _)| !matches!(*name, "input" | "target"));
    if frozen {
        inputs
            .iter_mut()
            .find(|(name, _)| *name == "freeze_selection")
            .ok_or("freeze selection absent")?
            .1 = br#"{"frozen_cohort_ordinals":["0"]}"#.to_vec();
    }
    for (ordinal, (input_role, target_role)) in TRAIN_PAIRS.iter().take(count).enumerate() {
        inputs.push((
            *input_role,
            pack("input", &[0.25 + ordinal as f32 * 0.125, -0.5, 0.75, 1.0])?,
        ));
        let target = if failing_second && ordinal == 1 {
            [f32::MAX; 4]
        } else {
            [0.125, -0.25 + ordinal as f32 * 0.0625, 0.5, 0.75]
        };
        inputs.push((*target_role, pack("target", &target)?));
    }
    fixture.write_request(
        label,
        "train",
        fixture.configuration(true)?,
        inputs,
        &FINAL,
        None,
    )
}

fn training_case(root: &Path) -> SessionCase<'_> {
    SessionCase {
        verb: "train",
        output: Path::new("outputs/next_parameters"),
        ..session_case(root)
    }
}

fn ordinary_train(root: &Path) -> Result<ProtocolJsonValue> {
    let output = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
        .args(["train", "--request"])
        .arg(root.join("request.json"))
        .arg("--report")
        .arg(root.join("outputs/report.json"))
        .output()?;
    assert!(output.status.success(), "{output:?}");
    Ok(parse_json(&fs::read(root.join("outputs/report.json"))?)?)
}

#[rstest::rstest]
#[case::fp32_adamw(false, false, false)]
#[case::bf16_adamw(true, false, false)]
#[case::fp32_hybrid(false, true, false)]
#[case::bf16_hybrid_frozen(true, true, true)]
fn should_preserve_every_final_state_byte_when_training_runs_in_uneven_chunks(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] frozen: bool,
) -> Result<()> {
    // Given: the same initialized real portable owner and seven distinct ordered input/target pairs.
    let fixture = Fixture::new(bf16, hybrid)?;
    let initial = fixture.initialize()?;
    let ordinary = training_sequence(&fixture, &initial, "ordinary_train", 7, false, frozen)?;
    let expected = ordinary_train(&ordinary)?;
    let session = training_sequence(&fixture, &initial, "session_train", 7, false, frozen)?;
    // When: the actual process advances the same native train owner across 1/2/1/3 steps.
    assert_uneven_prefix(
        training_case(&session),
        &ordinary.join("outputs/next_parameters"),
    )?;
    // Then: all four final artifacts and ordinary lineage/provenance agree byte-for-byte.
    for role in FINAL {
        assert_eq!(
            fs::read(session.join("outputs").join(role))?,
            fs::read(ordinary.join("outputs").join(role))?,
            "{role}"
        );
    }
    let actual = parse_json(&fs::read(session.join("outputs/report.json"))?)?;
    assert_eq!(field(&actual, "provenance"), field(&expected, "provenance"));
    Ok(())
}

#[rstest::rstest]
#[case::early_finish("early_finish", 2)]
#[case::trailing_after_finish("trailing_after_finish", 2)]
#[case::truncated_command("truncated_command", 4)]
#[case::excess_work("excess_work", 2)]
fn should_keep_training_state_unpublished_when_a_terminal_control_refuses(
    #[case] fault: &str,
    #[case] exit: i32,
) -> Result<()> {
    // Given: an actual finite initial train request, not the in-memory fixed-batch API.
    let fixture = Fixture::new(true, false)?;
    let initial = fixture.initialize()?;
    let root = training_sequence(&fixture, &initial, fault, 3, false, false)?;
    // When: the unchanged shared terminal controls refuse before final capture/publication.
    assert_terminal_refusal(training_case(&root), fault, exit)?;
    // Then: none of the four state outputs may escape the retired ordinary request.
    for role in FINAL {
        assert!(!root.join("outputs").join(role).exists());
    }
    Ok(())
}

#[test]
fn should_retire_training_after_a_later_refusal_even_when_an_earlier_chunk_completed() -> Result<()>
{
    // Given: a valid first update, a finite but overflowing second target, then later valid work.
    let fixture = Fixture::new(false, false)?;
    let initial = fixture.initialize()?;
    let root = training_sequence(&fixture, &initial, "failed_train_prefix", 3, true, false)?;
    // When: one RUN acknowledges one real optimizer update and the next RUN fails numerically.
    assert_failed_prefix(training_case(&root), 3)?;
    // Then: the actual child is terminal and no partial state is published or available for retry.
    for role in FINAL {
        assert!(!root.join("outputs").join(role).exists());
    }
    Ok(())
}

#[test]
fn should_preserve_final_training_state_when_the_finished_response_reader_is_closed() -> Result<()>
{
    // Given: a real finite train request whose complete state commits only on FINISH.
    let fixture = Fixture::new(true, true)?;
    let initial = fixture.initialize()?;
    let root = training_sequence(&fixture, &initial, "closed_train_response", 3, false, false)?;
    // When: the shared control closes the response reader after the final acknowledged work.
    // Then: transport failure cannot replace the ordinary committed success or four final states.
    assert_closed_response(training_case(&root))?;
    for role in FINAL {
        assert!(root.join("outputs").join(role).is_file());
    }
    Ok(())
}
