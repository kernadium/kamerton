//! Real-pipe cyclic `train_sequence_control/v1` session controls for `rust_burn`.

use super::super::{CPU_EXECUTION, ProcessDirectory};
use super::training::{
    STATE_ROLES, TrainingFixture, report, require_failure, tensor, training_case,
};
use kamerton_contracts::v1::{
    ProtocolJsonValue, SuccessfulProducerReport,
    snapshot_json::{field, string},
    validate_update_provenance,
};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    assert_completed_runs, assert_prepublication_refusal,
};
use std::{error::Error, fs};

#[test]
fn should_match_unrolled_cpu_training_when_cyclic_session_wraps_and_finishes_prefix()
-> Result<(), Box<dyn Error>> {
    // Given: K=2 distinct pairs, an unrolled 6-step ordinary train finishing on non-zero pair 1,
    // and a cyclic L=2^31-1 session.
    let mut unrolled = TrainingFixture::new(CPU_EXECUTION, "bf16", true)?;
    for ordinal in 0..6_usize {
        let pair = ordinal % 2;
        unrolled.inputs.insert(
            format!("step_{ordinal:08}_input"),
            tensor("input", [0.25 + pair as f32, -0.5])?,
        );
        unrolled.inputs.insert(
            format!("step_{ordinal:08}_target"),
            tensor("target", [0.125, -0.25])?,
        );
    }
    let ordinary = ProcessDirectory::new()?;
    let ordinary_request = unrolled.write(&ordinary, "train", &STATE_ROLES)?;
    let ordinary_out = ordinary.run_verb("train", std::str::from_utf8(&ordinary_request)?)?;
    assert_eq!(ordinary_out.status.code(), Some(0), "{ordinary_out:?}");

    let mut cyclic = TrainingFixture::new(CPU_EXECUTION, "bf16", true)?;
    cyclic.training(2, false, false)?;
    cyclic.inputs.insert(
        "train_sequence_control".into(),
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":2147483647}"#.to_vec(),
    );
    let session = ProcessDirectory::new()?;
    let cyclic_request = cyclic.write(&session, "train", &STATE_ROLES)?;

    // When: one-shot refuses train_sequence_control, while --session runs [1, 2, 3] and FINISHes.
    let one_shot_dir = ProcessDirectory::new()?;
    cyclic.write(&one_shot_dir, "train", &STATE_ROLES)?;
    let one_shot = one_shot_dir.run_verb("train", std::str::from_utf8(&cyclic_request)?)?;
    assert_eq!(one_shot.status.code(), Some(2), "{one_shot:?}");
    let one_shot_report = fs::read_to_string(one_shot_dir.root.join("out/report.json"))?;
    assert!(
        one_shot_report.contains("\"status\":\"usage_or_configuration_error\"")
            && one_shot_report.contains("unknown train shared input role"),
        "{one_shot_report}"
    );
    require_failure(&one_shot_dir, ProtocolJsonValue::Null)?;
    assert_completed_runs(
        training_case(&session),
        &ordinary.root.join("out/next_parameters.bin"),
        2_147_483_647,
        &[1, 2, 3],
    )?;

    // Then: all four final artifacts match unrolled train byte-for-byte, with 1 final step at pair 1.
    for role in STATE_ROLES {
        assert_eq!(
            fs::read(ordinary.root.join(format!("out/{role}.bin")))?,
            fs::read(session.root.join(format!("out/{role}.bin")))?,
            "{role}"
        );
    }
    let provenance = field(&report(&session)?, "provenance").ok_or("provenance absent")?;
    let Some(ProtocolJsonValue::Array(steps)) = field(&provenance, "train_steps") else {
        return Err("train_steps absent".into());
    };
    assert_eq!(steps.len(), 1);
    assert_eq!(field(&steps[0], "step_ordinal"), Some(string("00000001")));
    let decoded =
        SuccessfulProducerReport::decode(&fs::read(session.root.join("out/report.json"))?)
            .map_err(|error| format!("{error:?}"))?;
    let after = validate_update_provenance(&decoded).map_err(|error| format!("{error:?}"))?;
    assert_eq!(after.string_member("update_count"), Some("6"));
    Ok(())
}

#[test]
fn should_refuse_invalid_cyclic_control_before_reading_corrupt_step_tensors()
-> Result<(), Box<dyn Error>> {
    // Given: a cyclic session with a bad control schema alongside a corrupted step tensor file.
    let mut cyclic = TrainingFixture::new(CPU_EXECUTION, "fp32", false)?;
    cyclic.training(2, false, false)?;
    cyclic.inputs.insert(
        "train_sequence_control".into(),
        br#"{"schema":"wrong","step_count":3}"#.to_vec(),
    );
    let session = ProcessDirectory::new()?;
    cyclic.write(&session, "train", &STATE_ROLES)?;
    fs::write(
        session.root.join("step_00000000_input.bin"),
        b"corrupt step tensor",
    )?;
    // When: OPEN evaluates the cyclic train session request.
    assert_prepublication_refusal(training_case(&session), "opening", 2)?;
    // Then: exit 2 usage refusal precedes any tensor read with the exact message and null source.
    let failure_report = fs::read_to_string(session.root.join("out/report.json"))?;
    assert!(
        failure_report
            .contains("train control requires canonical schema and K <= step_count <= 2147483647"),
        "{failure_report}"
    );
    require_failure(&session, ProtocolJsonValue::Null)
}

#[rstest::rstest]
#[case::missing_step("missing")]
#[case::corrupt_step("corrupt")]
fn should_refuse_one_shot_train_with_control_before_reading_step_files(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a one-shot train request carrying train_sequence_control whose step file is missing or corrupt.
    let mut cyclic = TrainingFixture::new(CPU_EXECUTION, "fp32", false)?;
    cyclic.training(2, false, false)?;
    cyclic.inputs.insert(
        "train_sequence_control".into(),
        br#"{"schema":"kamerton.train-sequence-control/v1","step_count":5}"#.to_vec(),
    );
    let one_shot_dir = ProcessDirectory::new()?;
    let request = cyclic.write(&one_shot_dir, "train", &STATE_ROLES)?;
    let step_path = one_shot_dir.root.join("step_00000000_input.bin");
    if defect == "missing" {
        fs::remove_file(&step_path)?;
    } else {
        fs::write(&step_path, b"corrupt step tensor")?;
    }

    // When: one-shot `train --request` runs without reading step artifacts first.
    let result = one_shot_dir.run_verb("train", std::str::from_utf8(&request)?)?;

    // Then: route admission refuses with exit 2 usage error before any tensor I/O.
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    let failure_report = fs::read_to_string(one_shot_dir.root.join("out/report.json"))?;
    assert!(
        failure_report.contains("\"status\":\"usage_or_configuration_error\"")
            && failure_report.contains("unknown train shared input role"),
        "{failure_report}"
    );
    require_failure(&one_shot_dir, ProtocolJsonValue::Null)
}
