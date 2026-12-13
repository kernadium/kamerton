//! Educational-owned authored fixtures run the same real-pipe controls as optimized Rust.

use crate::fixture::{Fixture, binary32_pack};
use crate::training_fixture::{TrainingMatrixCase, training_case::*};
use kamerton_contracts::v1::{
    ProtocolJsonValue, canonicalize_protocol_json, parse_json,
    snapshot_json::{field, string},
};
use kamerton_runner_support::ordinary_session::pipe_test_support::{
    SessionCase, assert_closed_response, assert_completed_prefix, assert_failed_prefix,
    assert_prepublication_refusal, assert_terminal_refusal, assert_uneven_prefix,
};
use std::{error::Error, fs, path::Path};

const COMPILED_SOURCE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/source-binding.json"));

fn session_case(fixture: &Fixture) -> SessionCase<'_> {
    SessionCase {
        verb: "forward",
        binary: Path::new(env!("CARGO_BIN_EXE_kamerton-engine-rust_educational")),
        root: &fixture.root,
        source: COMPILED_SOURCE,
        output: Path::new("outputs/output.tensorpack"),
        report: Path::new("outputs/report.json"),
    }
}

fn sequence(bfloat16: bool, count: usize) -> Result<Fixture, Box<dyn Error>> {
    let mut fixture = Fixture::new(bfloat16, None)?;
    let final_input = fixture
        .inputs
        .remove("input")
        .ok_or("fixture input absent")?;
    fixture
        .inputs
        .insert("step_00000002_input".into(), final_input);
    for (role, values) in [
        ("step_00000000_input", [-2.0, 0.5, 0.25, -0.75]),
        ("step_00000001_input", [0.75, -0.25, 1.25, 0.5]),
    ] {
        fixture
            .inputs
            .insert(role.into(), binary32_pack("input", &[2, 2], &values)?);
    }
    fixture.inputs.insert(
        "forward_sequence_control".into(),
        format!(r#"{{"forward_count":{count},"schema":"kamerton.forward-sequence-control/v1"}}"#)
            .into_bytes(),
    );
    fixture.write()?;
    // OPEN embeds canonical request bytes; retain those exact bytes for the shared hash control.
    let request_path = fixture.root.join("request.json");
    let request = canonicalize_protocol_json(&parse_json(&fs::read(&request_path)?)?)?;
    fs::write(request_path, request)?;
    Ok(fixture)
}

#[rstest::rstest]
#[case::binary32(false)]
#[case::bfloat16(true)]
fn should_preserve_absolute_input_cursor_when_short_uneven_runs_finish(
    #[case] bfloat16: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: educational ordinary and session fixtures with identical K=3/N=7 work and state.
    let ordinary = sequence(bfloat16, 7)?;
    let session = sequence(bfloat16, 7)?;
    let output = ordinary.run()?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    // When: the family control runs the actual educational child with uneven prefixes.
    // Then: the shared assertions check exact ACKs and parity with its ordinary final output.
    assert_uneven_prefix(
        session_case(&session),
        &ordinary.root.join("outputs/output.tensorpack"),
    )
}

#[rstest::rstest]
#[case::binary32(false, 7)]
#[case::bfloat16(true, 7)]
#[case::safety_maximum(true, 2_147_483_647)]
fn should_publish_actual_prefix_below_k_when_forward_maximum_is_not_requested_work(
    #[case] bfloat16: bool,
    #[case] maximum: usize,
) -> Result<(), Box<dyn Error>> {
    // Given: an independent ordinary first-input call and K=3 session using the same model.
    let mut ordinary = Fixture::new(bfloat16, None)?;
    ordinary.inputs.insert(
        "input".into(),
        binary32_pack("input", &[2, 2], &[-2.0, 0.5, 0.25, -0.75])?,
    );
    ordinary.write()?;
    let output = ordinary.run()?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    let session = sequence(bfloat16, maximum)?;
    // When: the actual child admits even the safety maximum and finishes after one real forward.
    // Then: true completed work and the last prediction agree, without work/allocation by maximum.
    assert_completed_prefix(
        session_case(&session),
        &ordinary.root.join("outputs/output.tensorpack"),
        maximum,
        1,
    )
}

kamerton_runner_support::terminal_refusal_cases! {
    fn should_refuse_invalid_terminal_controls_without_publishing_output(
        #[case] fault: &str,
        #[case] exit: i32,
    ) -> Result<(), Box<dyn Error>> {
        // Given: the educational engine's finite authored prediction request.
        let fixture = sequence(true, 3)?;
        // When: the shared real-pipe control sends the named invalid command.
        // Then: every engine must retain only its ordinary failure report with the expected exit.
        assert_terminal_refusal(session_case(&fixture), fault, exit)
    }
}

#[test]
fn should_preserve_committed_report_when_finished_response_pipe_is_closed()
-> Result<(), Box<dyn Error>> {
    // Given: the educational engine's own finite request and registered compiled source.
    let fixture = sequence(true, 3)?;
    // When: the shared control closes the response pipe after the final RUN acknowledgement.
    // Then: the actual committed success and prediction survive the terminal transport error.
    assert_closed_response(session_case(&fixture))
}

pub(crate) const STATE_ROLES: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

pub(crate) fn training_case(fixture: &Fixture) -> SessionCase<'_> {
    SessionCase {
        verb: "train",
        output: Path::new("outputs/next_parameters.tensorpack"),
        ..session_case(fixture)
    }
}

pub(crate) fn write_training(fixture: &Fixture) -> Result<(), Box<dyn Error>> {
    crate::train_fixture::write(fixture, false)?;
    let path = fixture.root.join("request.json");
    fs::write(
        &path,
        canonicalize_protocol_json(&parse_json(&fs::read(&path)?)?)?,
    )?;
    Ok(())
}

pub(crate) fn source_configuration(fixture: &Fixture) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    let descriptor = parse_json(
        fixture
            .inputs
            .get("optimizer_state")
            .ok_or("state absent")?,
    )?;
    Ok(field(&descriptor, "configuration_sha256").ok_or("configuration digest absent")?)
}

pub(crate) fn provenance(fixture: &Fixture) -> Result<ProtocolJsonValue, Box<dyn Error>> {
    Ok(
        field(&parse_json(fixture.report()?.as_bytes())?, "provenance")
            .ok_or("provenance absent")?,
    )
}

pub(crate) fn require_training_failure_source(
    fixture: &Fixture,
    expected: ProtocolJsonValue,
) -> Result<(), Box<dyn Error>> {
    assert_eq!(
        field(&provenance(fixture)?, "source_state_configuration_sha256"),
        Some(expected)
    );
    for role in STATE_ROLES {
        assert!(
            !fixture
                .root
                .join("outputs")
                .join(format!("{role}.tensorpack"))
                .exists()
        );
    }
    Ok(())
}

#[rstest::rstest]
#[case::binary32_adamw(BINARY32_ADAMW)]
#[case::bfloat16_adamw(BFLOAT16_ADAMW)]
#[case::binary32_hybrid_cross_entropy(BINARY32_HYBRID_CROSS_ENTROPY)]
#[case::bfloat16_hybrid_cross_entropy(BFLOAT16_HYBRID_CROSS_ENTROPY)]
#[case::binary32_all_frozen(BINARY32_ALL_FROZEN)]
#[case::bfloat16_hybrid_all_frozen(BFLOAT16_HYBRID_ALL_FROZEN)]
fn should_preserve_training_state_and_provenance_across_uneven_chunks(
    #[case] case: TrainingMatrixCase,
) -> Result<(), Box<dyn Error>> {
    // Given: independently initialized ordinary/session requests with seven original pairs.
    let TrainingMatrixCase {
        bfloat16,
        hybrid,
        cross_entropy,
        freeze,
    } = case;
    let mut ordinary = crate::train_fixture::new(bfloat16, hybrid, cross_entropy, 7)?;
    let mut session = crate::train_fixture::new(bfloat16, hybrid, cross_entropy, 7)?;
    if freeze.is_frozen() {
        crate::train_fixture::freeze_all(&mut ordinary);
        crate::train_fixture::freeze_all(&mut session);
    }
    let output = crate::train_fixture::run(&ordinary, false)?;
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    write_training(&session)?;
    // When: real-pipe RUNs consume contiguous prefixes 1/2/1/3 with no intermediate publication.
    assert_uneven_prefix(
        training_case(&session),
        &ordinary.root.join("outputs/next_parameters.tensorpack"),
    )?;
    // Then: all final state bytes and complete lineage equal ordinary training, including freeze.
    for role in STATE_ROLES {
        assert_eq!(
            crate::training_fixture::output(&ordinary, role)?,
            crate::training_fixture::output(&session, role)?
        );
    }
    assert_eq!(provenance(&ordinary)?, provenance(&session)?);
    assert_eq!(
        field(&provenance(&session)?, "source_state_configuration_sha256"),
        Some(source_configuration(&session)?)
    );
    Ok(())
}

kamerton_runner_support::terminal_refusal_cases! {
    fn should_retain_admitted_training_source_on_terminal_refusal(
        #[case] fault: &str,
        #[case] exit: i32,
    ) -> Result<(), Box<dyn Error>> {
        // Given: the actual persisted state is authenticated and admitted before READY.
        let fixture = crate::train_fixture::new(true, true, false, 3)?;
        write_training(&fixture)?;
        // When: an actual malformed wire/FINISH control retires the prepared owner.
        assert_terminal_refusal(training_case(&fixture), fault, exit)?;
        // Then: no final state exists, and failure lineage retains the original admitted source.
        require_training_failure_source(&fixture, source_configuration(&fixture)?)
    }
}

#[test]
fn should_leave_training_source_null_before_input_authentication() -> Result<(), Box<dyn Error>> {
    // Given: the declared state digest no longer authenticates the actual source bytes.
    let fixture = crate::train_fixture::new(false, false, false, 3)?;
    write_training(&fixture)?;
    fs::write(
        fixture.root.join("parameters.tensorpack"),
        b"corrupt authenticated source",
    )?;
    // When: OPEN fails before a native state is admitted or READY can be written.
    assert_prepublication_refusal(training_case(&fixture), "opening", 4)?;
    // Then: no invented source identity or numerical state is published.
    require_training_failure_source(&fixture, ProtocolJsonValue::Null)
}

#[rstest::rstest]
#[case::ready_reader("ready_reader")]
#[case::run_reader("run_reader")]
fn should_retain_training_source_when_prepublication_reader_closes(
    #[case] phase: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: a genuine prepared train owner, optionally advanced through one update.
    let fixture = crate::train_fixture::new(false, false, false, 3)?;
    write_training(&fixture)?;
    // When: the READY or RUN acknowledgement encounters an actual closed pipe.
    assert_prepublication_refusal(training_case(&fixture), phase, 4)?;
    // Then: retirement publishes failure with the cached pre-update source, never final tensors.
    require_training_failure_source(&fixture, source_configuration(&fixture)?)
}

#[test]
fn should_retire_training_owner_after_late_numerical_refusal() -> Result<(), Box<dyn Error>> {
    // Given: finite admitted targets overflow MSE only in the second original pair.
    let mut fixture = crate::train_fixture::new(false, false, false, 3)?;
    fixture.inputs.insert(
        "step_00000001_target".into(),
        binary32_pack("target", &[2, 2], &[f32::MAX; 4])?,
    );
    write_training(&fixture)?;
    // When: one successful RUN is acknowledged before the later numerical failure.
    assert_failed_prefix(training_case(&fixture), 3)?;
    // Then: the original source survives, but partial state and later pairs cannot be published.
    require_training_failure_source(&fixture, source_configuration(&fixture)?)
}

#[test]
fn should_preserve_committed_training_when_terminal_reader_closes() -> Result<(), Box<dyn Error>> {
    // Given: all original pairs can complete before a transport-only terminal failure.
    let fixture = crate::train_fixture::new(true, true, false, 3)?;
    write_training(&fixture)?;
    // When: publication commits before the FINISHED response encounters the closed reader.
    assert_closed_response(training_case(&fixture))?;
    // Then: success and every final state artifact remain; no failure report replaces them.
    for role in STATE_ROLES {
        assert!(!crate::training_fixture::output(&fixture, role)?.is_empty());
    }
    let report = parse_json(fixture.report()?.as_bytes())?;
    assert_eq!(field(&report, "status"), Some(string("success")));
    assert_eq!(
        field(&provenance(&fixture)?, "source_state_configuration_sha256"),
        Some(source_configuration(&fixture)?)
    );
    Ok(())
}
