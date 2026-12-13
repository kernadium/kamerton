//! Real-pipe cyclic `train_sequence_control` session parity and early-refusal tests for optimized.

use super::{TRAIN_PAIRS, ordinary_train, training_case};
use crate::fixture::{FINAL, Fixture, Result, Run, pack, training_inputs};
use kamerton_contracts::v1::{ProtocolJsonValue, parse_json, snapshot_json::field};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    assert_completed_runs, assert_prepublication_refusal,
};
use std::{fs, path::PathBuf, process::Command};

struct CyclicSessionFixtures {
    ordinary: PathBuf,
    one_shot: PathBuf,
    session: PathBuf,
}

fn write_unrolled_and_cyclic_requests(
    fixture: &Fixture,
    initial: &Run,
) -> Result<CyclicSessionFixtures> {
    let pair_payloads = [
        (
            pack("input", &[0.25, -0.5, 0.75, 1.0])?,
            pack("target", &[0.125, -0.25, 0.5, 0.75])?,
        ),
        (
            pack("input", &[0.375, -0.5, 0.75, 1.0])?,
            pack("target", &[0.125, -0.1875, 0.5, 0.75])?,
        ),
    ];
    let mut unrolled_inputs = training_inputs(initial)?;
    unrolled_inputs.retain(|(name, _)| !matches!(*name, "input" | "target"));
    for (ordinal, (input_role, target_role)) in TRAIN_PAIRS.iter().take(6).enumerate() {
        let (ref inp, ref tgt) = pair_payloads[ordinal % 2];
        unrolled_inputs.push((*input_role, inp.clone()));
        unrolled_inputs.push((*target_role, tgt.clone()));
    }
    let ordinary = fixture.write_request(
        "cyclic_ordinary",
        "train",
        fixture.configuration(true)?,
        unrolled_inputs,
        &FINAL,
        None,
    )?;
    let mut cyclic_inputs = training_inputs(initial)?;
    cyclic_inputs.retain(|(name, _)| !matches!(*name, "input" | "target"));
    cyclic_inputs.push((
        "train_sequence_control",
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#.to_vec(),
    ));
    for (ordinal, (input_role, target_role)) in TRAIN_PAIRS.iter().take(2).enumerate() {
        let (ref inp, ref tgt) = pair_payloads[ordinal];
        cyclic_inputs.push((*input_role, inp.clone()));
        cyclic_inputs.push((*target_role, tgt.clone()));
    }
    let one_shot = fixture.write_request(
        "cyclic_one_shot",
        "train",
        fixture.configuration(true)?,
        cyclic_inputs.clone(),
        &FINAL,
        None,
    )?;
    let session = fixture.write_request(
        "cyclic_session",
        "train",
        fixture.configuration(true)?,
        cyclic_inputs,
        &FINAL,
        None,
    )?;
    Ok(CyclicSessionFixtures {
        ordinary,
        one_shot,
        session,
    })
}

#[test]
fn should_match_unrolled_training_when_cyclic_session_wraps_and_finishes_prefix() -> Result<()> {
    // Given: K=2 distinct pairs, an unrolled 6-step ordinary train finishing on non-zero pair 1,
    // and a cyclic L=2^31-1 session.
    let fixture = Fixture::new(true, true)?;
    let initial = fixture.initialize()?;
    let requests = write_unrolled_and_cyclic_requests(&fixture, &initial)?;
    ordinary_train(&requests.ordinary)?;

    // When: one-shot refuses train_sequence_control (exit 2), while --session runs [1, 2, 3].
    let refused = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
        .args(["train", "--request"])
        .arg(requests.one_shot.join("request.json"))
        .arg("--report")
        .arg(requests.one_shot.join("outputs/report.json"))
        .output()?;
    assert_eq!(refused.status.code(), Some(2), "{refused:?}");
    let refused_report = fs::read_to_string(requests.one_shot.join("outputs/report.json"))?;
    assert!(
        refused_report.contains("\"status\":\"usage_or_configuration_error\"")
            && refused_report.contains("unknown train shared input role"),
        "{refused_report}"
    );
    for role in FINAL {
        assert!(!requests.one_shot.join("outputs").join(role).exists());
    }
    assert_completed_runs(
        training_case(&requests.session),
        &requests.ordinary.join("outputs/next_parameters"),
        2_147_483_647,
        &[1, 2, 3],
    )?;

    // Then: all four final artifacts match unrolled train byte-for-byte, with 1 final step at pair 1.
    for role in FINAL {
        assert_eq!(
            fs::read(requests.session.join("outputs").join(role))?,
            fs::read(requests.ordinary.join("outputs").join(role))?,
            "{role}"
        );
    }
    let report_bytes = fs::read(requests.session.join("outputs/report.json"))?;
    let report = parse_json(&report_bytes)?;
    let provenance = field(&report, "provenance").ok_or("provenance absent")?;
    let Some(ProtocolJsonValue::Array(steps)) = field(&provenance, "train_steps") else {
        return Err("train_steps absent".into());
    };
    assert_eq!(steps.len(), 1);
    assert_eq!(
        field(&steps[0], "step_ordinal"),
        Some(kamerton_contracts::v1::snapshot_json::string("00000001"))
    );
    let decoded = kamerton_contracts::v1::SuccessfulProducerReport::decode(&report_bytes)
        .map_err(|error| format!("{error:?}"))?;
    let after = kamerton_contracts::v1::validate_update_provenance(&decoded)
        .map_err(|error| format!("{error:?}"))?;
    assert_eq!(after.string_member("update_count"), Some("6"));
    Ok(())
}

#[test]
fn should_refuse_cyclic_session_control_defect_before_reading_corrupt_step_tensor() -> Result<()> {
    // Given: a cyclic session with step_count < K alongside a corrupt step_00000000_input payload.
    let fixture = Fixture::new(true, true)?;
    let initial = fixture.initialize()?;
    let mut inputs = training_inputs(&initial)?;
    inputs.retain(|(name, _)| !matches!(*name, "input" | "target"));
    inputs.push((
        "train_sequence_control",
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":1}"#.to_vec(),
    ));
    inputs.push((
        "step_00000000_input",
        pack("input", &[1.0, -0.5, 0.25, 0.75])?,
    ));
    inputs.push((
        "step_00000000_target",
        pack("target", &[0.125, -0.25, 0.5, 0.75])?,
    ));
    inputs.push((
        "step_00000001_input",
        pack("input", &[0.375, -0.5, 0.75, 1.0])?,
    ));
    inputs.push((
        "step_00000001_target",
        pack("target", &[0.125, -0.1875, 0.5, 0.75])?,
    ));
    let root = fixture.write_request(
        "cyclic_bad_control_corrupt_step",
        "train",
        fixture.configuration(true)?,
        inputs,
        &FINAL,
        None,
    )?;
    fs::write(root.join("step_00000000_input"), b"not-a-tensorpack")?;

    // When: OPEN evaluates the cyclic session before materializing any step tensor.
    assert_prepublication_refusal(training_case(&root), "opening", 2)?;

    // Then: control validation refuses with Usage (exit 2), exact message, and zero outputs.
    let report = fs::read_to_string(root.join("outputs/report.json"))?;
    assert!(
        report
            .contains("train control requires canonical schema and K <= step_count <= 2147483647"),
        "{report}"
    );
    for role in FINAL {
        assert!(!root.join("outputs").join(role).exists());
    }
    Ok(())
}

#[rstest::rstest]
#[case::missing_step("missing")]
#[case::corrupt_step("corrupt")]
fn should_refuse_one_shot_train_with_control_before_reading_step_files(
    #[case] defect: &str,
) -> Result<()> {
    // Given: a one-shot train request carrying train_sequence_control whose step file is missing or corrupt.
    let fixture = Fixture::new(true, true)?;
    let initial = fixture.initialize()?;
    let requests = write_unrolled_and_cyclic_requests(&fixture, &initial)?;
    let step_path = requests.one_shot.join("step_00000000_input");
    if defect == "missing" {
        fs::remove_file(&step_path)?;
    } else {
        fs::write(&step_path, b"corrupt step tensor")?;
    }

    // When: one-shot `train --request` runs without reading step artifacts first.
    let refused = Command::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_optimized"))
        .args(["train", "--request"])
        .arg(requests.one_shot.join("request.json"))
        .arg("--report")
        .arg(requests.one_shot.join("outputs/report.json"))
        .output()?;

    // Then: route admission refuses with exit 2 usage error before any tensor I/O.
    assert_eq!(refused.status.code(), Some(2), "{refused:?}");
    let report = fs::read_to_string(requests.one_shot.join("outputs/report.json"))?;
    assert!(
        report.contains("\"status\":\"usage_or_configuration_error\"")
            && report.contains("unknown train shared input role"),
        "{report}"
    );
    for role in FINAL {
        assert!(!requests.one_shot.join("outputs").join(role).exists());
    }
    Ok(())
}
