//! Real-pipe cyclic train_sequence_control/v1 and positive-prefix training session controls.

use crate::fixture::{Fixture, binary32_pack};
use crate::ordinary_session_cases::{
    STATE_ROLES, provenance, require_training_failure_source, source_configuration, training_case,
    write_training,
};
use crate::training_fixture::{TrainingMatrixCase, output, training_case::*};
use kamerton_contracts::v1::{
    ProtocolJsonValue,
    snapshot_json::{field, string},
};

const PROTOCOL_CONTROL_ROLE: &str = "train_sequence_control";
const PROTOCOL_CONTROL_SCHEMA: &str = "kamerton.train-sequence-control/v1";
const PROTOCOL_MAXIMUM_STEPS: usize = 2_147_483_647;
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    assert_completed_runs, assert_failed_prefix, assert_partial_finish_refusal,
    assert_prepublication_refusal, assert_terminal_refusal,
};
use std::{error::Error, fs};

fn control_payload(step_count: usize) -> Vec<u8> {
    format!(r#"{{"schema":"{PROTOCOL_CONTROL_SCHEMA}","step_count":{step_count}}}"#).into_bytes()
}

fn new_cyclic_fixture(
    case: TrainingMatrixCase,
    pair_count: usize,
    step_count: usize,
) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture =
        crate::train_fixture::new(case.bfloat16, case.hybrid, case.cross_entropy, pair_count)?;
    if case.freeze.is_frozen() {
        crate::train_fixture::freeze_all(&mut fixture);
    }
    fixture
        .inputs
        .insert(PROTOCOL_CONTROL_ROLE.into(), control_payload(step_count));
    Ok(fixture)
}

fn new_unrolled_fixture(
    case: TrainingMatrixCase,
    cyclic_source: &Fixture,
    pair_count: usize,
    total_steps: usize,
) -> Result<Fixture, Box<dyn Error>> {
    let mut unrolled =
        crate::train_fixture::new(case.bfloat16, case.hybrid, case.cross_entropy, 1)?;
    if case.freeze.is_frozen() {
        crate::train_fixture::freeze_all(&mut unrolled);
    }
    unrolled.inputs.retain(|name, _| !name.starts_with("step_"));
    for step in 0..total_steps {
        let wrapped = step % pair_count;
        for role in ["input", "target"] {
            let source_key = format!("step_{wrapped:08}_{role}");
            let bytes = cyclic_source
                .inputs
                .get(&source_key)
                .ok_or("cyclic source pair absent")?
                .clone();
            unrolled
                .inputs
                .insert(format!("step_{step:08}_{role}"), bytes);
        }
    }
    Ok(unrolled)
}

fn assert_single_cyclic_provenance(
    session_provenance: &ProtocolJsonValue,
    unrolled_provenance: &ProtocolJsonValue,
    expected_completed: usize,
    expected_ordinal: &str,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        session_provenance
            .object_members()
            .ok_or("provenance object")?
            .len(),
        5
    );
    let ProtocolJsonValue::Array(session_steps) =
        field(session_provenance, "train_steps").ok_or("session train_steps")?
    else {
        return Err("session train_steps not array".into());
    };
    let ProtocolJsonValue::Array(unrolled_steps) =
        field(unrolled_provenance, "train_steps").ok_or("unrolled train_steps")?
    else {
        return Err("unrolled train_steps not array".into());
    };
    assert_eq!(session_steps.len(), 1);
    assert_eq!(unrolled_steps.len(), expected_completed);
    let final_cyclic = &session_steps[0];
    let final_unrolled = &unrolled_steps[expected_completed - 1];
    assert_eq!(
        field(final_cyclic, "step_ordinal"),
        Some(string(expected_ordinal))
    );
    assert_eq!(field(final_cyclic, "loss"), field(final_unrolled, "loss"));
    assert_eq!(
        field(final_cyclic, "incoming_parameter_generation_id"),
        field(final_unrolled, "incoming_parameter_generation_id")
    );
    assert_eq!(
        field(final_cyclic, "outgoing_parameter_generation_id"),
        field(final_unrolled, "outgoing_parameter_generation_id")
    );
    let update = field(session_provenance, "update_evidence").ok_or("update_evidence")?;
    let before = field(&update, "before").ok_or("before")?;
    let after = field(&update, "after").ok_or("after")?;
    assert_eq!(field(&before, "update_count"), Some(string("0")));
    assert_eq!(
        field(&after, "update_count"),
        Some(string(expected_completed.to_string()))
    );
    assert_eq!(
        field(final_cyclic, "outgoing_parameter_generation_id"),
        field(&after, "parameter_generation_id")
    );
    if expected_completed == 1 {
        assert_eq!(
            field(final_cyclic, "incoming_parameter_generation_id"),
            field(&before, "parameter_generation_id")
        );
    } else {
        assert_ne!(
            field(final_cyclic, "incoming_parameter_generation_id"),
            field(&before, "parameter_generation_id")
        );
    }
    Ok(())
}

#[rstest::rstest]
fn should_match_unrolled_ordinary_train_when_cyclic_session_wraps_and_finishes_early(
    #[values(
        BINARY32_ADAMW,
        BFLOAT16_ADAMW,
        BINARY32_HYBRID_CROSS_ENTROPY,
        BFLOAT16_HYBRID_CROSS_ENTROPY,
        BINARY32_ALL_FROZEN,
        BFLOAT16_HYBRID_ALL_FROZEN
    )]
    case: TrainingMatrixCase,
) -> Result<(), Box<dyn Error>> {
    // Given: a K=3 cyclic session with L=2^31-1 and an unrolled 8-step ordinary train fixture
    // finishing on non-zero wrapped pair index 1 (ordinal "00000001").
    let session = new_cyclic_fixture(case, 3, PROTOCOL_MAXIMUM_STEPS)?;
    let unrolled = new_unrolled_fixture(case, &session, 3, 8)?;
    let ordinary_output = crate::train_fixture::run(&unrolled, false)?;
    assert_eq!(
        ordinary_output.status.code(),
        Some(0),
        "{ordinary_output:?}"
    );
    write_training(&session)?;
    // When: real-pipe RUNs execute [2, 3, 3] across wrap-around and FINISH early at 8 << L.
    assert_completed_runs(
        training_case(&session),
        &unrolled.root.join("outputs/next_parameters.tensorpack"),
        PROTOCOL_MAXIMUM_STEPS,
        &[2, 3, 3],
    )?;
    // Then: all four final-state artifacts match bit-for-bit and provenance holds 1 final record.
    for role in STATE_ROLES {
        assert_eq!(output(&unrolled, role)?, output(&session, role)?);
    }
    assert_single_cyclic_provenance(
        &provenance(&session)?,
        &provenance(&unrolled)?,
        8,
        "00000001",
    )
}

#[test]
fn should_bind_incoming_generation_to_before_state_when_cyclic_session_finishes_after_one_step()
-> Result<(), Box<dyn Error>> {
    // Given: K=3 cyclic session with L=2^31-1 and a 1-step ordinary reference.
    let session = new_cyclic_fixture(BFLOAT16_ADAMW, 3, PROTOCOL_MAXIMUM_STEPS)?;
    let unrolled = new_unrolled_fixture(BFLOAT16_ADAMW, &session, 3, 1)?;
    let ordinary_output = crate::train_fixture::run(&unrolled, false)?;
    assert_eq!(
        ordinary_output.status.code(),
        Some(0),
        "{ordinary_output:?}"
    );
    write_training(&session)?;
    // When: the cyclic session completes exactly one step and finishes early below K and L.
    assert_completed_runs(
        training_case(&session),
        &unrolled.root.join("outputs/next_parameters.tensorpack"),
        PROTOCOL_MAXIMUM_STEPS,
        &[1],
    )?;
    // Then: all outputs match and single-step incoming generation equals update_evidence.before.
    for role in STATE_ROLES {
        assert_eq!(output(&unrolled, role)?, output(&session, role)?);
    }
    assert_single_cyclic_provenance(
        &provenance(&session)?,
        &provenance(&unrolled)?,
        1,
        "00000000",
    )
}

#[test]
fn should_resume_training_from_cyclic_train_session_producer_report() -> Result<(), Box<dyn Error>>
{
    // Given: a frozen cyclic train session completing 7 wrapped updates over K=3 pairs.
    let session = new_cyclic_fixture(BINARY32_ALL_FROZEN, 3, 100)?;
    let unrolled = new_unrolled_fixture(BINARY32_ALL_FROZEN, &session, 3, 7)?;
    assert_eq!(
        crate::train_fixture::run(&unrolled, false)?.status.code(),
        Some(0)
    );
    write_training(&session)?;
    assert_completed_runs(
        training_case(&session),
        &unrolled.root.join("outputs/next_parameters.tensorpack"),
        100,
        &[2, 5],
    )?;
    // When: a follow-on ordinary train resumes from those frozen next-state artifacts + cyclic report.
    let mut resumed = crate::train_fixture::new(false, false, false, 1)?;
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        resumed
            .inputs
            .insert(role.into(), output(&session, &format!("next_{role}"))?);
    }
    resumed.inputs.insert(
        "parameter_state_report".into(),
        session.report()?.into_bytes(),
    );
    let resumed_output = crate::train_fixture::run(&resumed, false)?;
    // Then: producer lineage validation accepts the cyclic report and advances update_count to 8.
    assert_eq!(
        resumed_output.status.code(),
        Some(0),
        "{}",
        resumed.report().unwrap_or_default()
    );
    let update = field(&provenance(&resumed)?, "update_evidence").ok_or("update")?;
    assert_eq!(
        field(&field(&update, "before").ok_or("before")?, "update_count"),
        Some(string("7"))
    );
    assert_eq!(
        field(&field(&update, "after").ok_or("after")?, "update_count"),
        Some(string("8"))
    );
    Ok(())
}

#[test]
fn should_refuse_train_sequence_control_on_one_shot_train() -> Result<(), Box<dyn Error>> {
    // Given: a valid cyclic train fixture containing train_sequence_control.
    let fixture = new_cyclic_fixture(BINARY32_ADAMW, 3, 7)?;
    // When: it is submitted to one-shot `train --request` rather than `--session`.
    let result = crate::train_fixture::run(&fixture, false)?;
    // Then: one-shot train refuses with exit 2, usage status, and exact unknown-role message.
    assert_eq!(result.status.code(), Some(2));
    assert_eq!(fixture.output_names()?, ["report.json"]);
    let report = fixture.report()?;
    assert!(
        report.contains("\"status\":\"usage_or_configuration_error\""),
        "{report}"
    );
    assert!(
        report.contains("unknown train shared input role"),
        "{report}"
    );
    Ok(())
}

#[rstest::rstest]
#[case::missing_step("missing")]
#[case::corrupt_step("corrupt")]
fn should_refuse_one_shot_train_with_control_before_reading_step_files(
    #[case] defect: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a one-shot train request carrying train_sequence_control whose step file is missing or corrupt.
    let fixture = new_cyclic_fixture(BINARY32_ADAMW, 3, 7)?;
    crate::train_fixture::write(&fixture, false)?;
    let step_path = fixture.root.join("step_00000000_input.tensorpack");
    if defect == "missing" {
        fs::remove_file(&step_path)?;
    } else {
        fs::write(&step_path, b"corrupt step tensor")?;
    }

    // When: one-shot `train --request` runs without reading step artifacts first.
    let result = crate::training_fixture::run_written_verb(&fixture, "train", false)?;

    // Then: route admission refuses with exit 2 usage error before any tensor I/O.
    assert_eq!(result.status.code(), Some(2), "{result:?}");
    assert_eq!(fixture.output_names()?, ["report.json"]);
    let report = fixture.report()?;
    assert!(
        report.contains("\"status\":\"usage_or_configuration_error\"")
            && report.contains("unknown train shared input role"),
        "{report}"
    );
    Ok(())
}

kamerton_runner_support::terminal_refusal_cases! {
    fn should_refuse_invalid_terminal_controls_on_cyclic_train_session(
        #[case] fault: &str,
        #[case] exit: i32,
    ) -> Result<(), Box<dyn Error>> {
        // Given: an admitted K=3, L=3 cyclic train session.
        let fixture = new_cyclic_fixture(BFLOAT16_ADAMW, 3, 3)?;
        write_training(&fixture)?;
        // When: an invalid terminal control is sent over the real session pipe.
        assert_terminal_refusal(training_case(&fixture), fault, exit)?;
        // Then: no state artifact is published and admitted source lineage is retained.
        require_training_failure_source(&fixture, source_configuration(&fixture)?)
    }
}

#[rstest::rstest]
#[case::limit_mismatch(
    "limit_mismatch",
    2,
    "OPEN work limit differs from authenticated request"
)]
#[case::corrupt_control_digest("corrupt_control_digest", 4, "train control authentication failed")]
#[case::bad_control_schema(
    "bad_control_schema",
    2,
    "train control requires canonical schema and K <= step_count <= 2147483647"
)]
#[case::repeated_pair(
    "repeated_pair",
    2,
    "cyclic train request repeats an (input, target) pair identity"
)]
fn should_refuse_invalid_cyclic_control_before_state_materialization(
    #[case] defect: &str,
    #[case] expected_exit: i32,
    #[case] expected_message: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a cyclic train fixture with one planted opening control or pair-identity defect.
    let mut fixture = new_cyclic_fixture(BINARY32_ADAMW, 3, 3)?;
    match defect {
        "limit_mismatch" => {
            fixture
                .inputs
                .insert(PROTOCOL_CONTROL_ROLE.into(), control_payload(5));
        }
        "bad_control_schema" => {
            fixture.inputs.insert(
                PROTOCOL_CONTROL_ROLE.into(),
                br#"{"schema":"wrong","step_count":3}"#.to_vec(),
            );
        }
        "repeated_pair" => {
            let dup_in = fixture.inputs["step_00000000_input"].clone();
            let dup_tgt = fixture.inputs["step_00000000_target"].clone();
            fixture.inputs.insert("step_00000001_input".into(), dup_in);
            fixture
                .inputs
                .insert("step_00000001_target".into(), dup_tgt);
        }
        "corrupt_control_digest" => {}
        _ => return Err("unknown defect".into()),
    }
    write_training(&fixture)?;
    // Corrupt a step tensor on disk alongside each defect: control refusal must precede tensor I/O.
    fs::write(
        fixture.root.join("step_00000000_input.tensorpack"),
        b"corrupt step tensor",
    )?;
    if defect == "corrupt_control_digest" {
        fs::write(
            fixture
                .root
                .join(format!("{PROTOCOL_CONTROL_ROLE}.tensorpack")),
            b"tampered control",
        )?;
    }
    // When: OPEN runs with session_work_limit=3 against the defective request.
    assert_prepublication_refusal(training_case(&fixture), "opening", expected_exit)?;
    // Then: no state outputs exist, exact error message matches, and source remains null.
    assert!(
        fixture.report()?.contains(expected_message),
        "unexpected report: {}",
        fixture.report()?
    );
    require_training_failure_source(&fixture, ProtocolJsonValue::Null)
}

#[test]
fn should_preserve_exact_early_finish_refusal_for_non_cyclic_train_session()
-> Result<(), Box<dyn Error>> {
    // Given: a plain non-cyclic K=3 train session without train_sequence_control.
    let fixture = crate::train_fixture::new(false, false, false, 3)?;
    write_training(&fixture)?;
    // When: the controller completes 1 of 3 steps and attempts early FINISH.
    assert_partial_finish_refusal(training_case(&fixture), 3, 1)?;
    // Then: non-cyclic train refuses early FINISH with exit 2 and zero published outputs.
    require_training_failure_source(&fixture, source_configuration(&fixture)?)
}

#[test]
fn should_retire_cyclic_train_owner_on_late_nonfinite_step_without_publishing_partial_state()
-> Result<(), Box<dyn Error>> {
    // Given: a cyclic K=3, L=3 train session whose second pair overflows MSE loss.
    let mut fixture = new_cyclic_fixture(BINARY32_ADAMW, 3, 3)?;
    fixture.inputs.insert(
        "step_00000001_target".into(),
        binary32_pack("target", &[2, 2], &[f32::MAX; 4])?,
    );
    write_training(&fixture)?;
    // When: RUN(1) succeeds and the following RUN(2) hits non-finite overflow on step 2.
    assert_failed_prefix(training_case(&fixture), 3)?;
    // Then: no partial state is published and the failure report retains the admitted source.
    require_training_failure_source(&fixture, source_configuration(&fixture)?)
}
