//! Actual standalone backward reuses native math, exact source authority and report-last publication.

use crate::backward_fixture::{fingerprint, new, run};
use crate::fixture::{binary32_pack, records};
use crate::training_fixture::{SourceBinding, assert_refused_verb_without_publication, output};
use kamerton_contracts::v1::ElementDataType;
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::fp32_mse(false, false, false)]
#[case::bf16_mse(true, false, false)]
#[case::fp32_ce(false, true, false)]
#[case::bf16_ce(true, true, false)]
#[case::fp32_configured_optimizer(false, false, true)]
#[case::bf16_configured_optimizer(true, false, true)]
fn should_publish_exact_incoming_gradients_when_backward_uses_authenticated_graph_only_parameters(
    #[case] bf16: bool,
    #[case] ce: bool,
    #[case] optimizer: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual init-produced parameter bytes, original sources and optional optimizer configuration only.
    let fixture = new(bf16, ce, optimizer)?;
    let training = crate::training_fixture::new(bf16, false, ce)?;
    let prior = fixture.inputs.clone();
    let identity = fingerprint(&fixture)?;
    // When: standalone backward and train-step evaluate the same incoming graph through real processes.
    let process = run(&fixture, true)?;
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert_eq!(
        crate::training_fixture::run(&training, true)?.status.code(),
        Some(0)
    );
    // Then: both gradient artifacts match exactly, but backward publishes no parameter or optimizer update.
    assert!(process.stdout.is_empty() && process.stderr.is_empty());
    for role in &fixture.outputs {
        assert_eq!(output(&fixture, role)?, output(&training, role)?);
    }
    let gradient = records(&output(&fixture, "gradient_snapshot")?)?;
    assert!(!gradient.is_empty());
    assert!(
        gradient
            .iter()
            .all(|record| record.data_type() == ElementDataType::Binary32)
    );
    let backward = records(&output(&fixture, "backward_output")?)?;
    assert_eq!(backward.len(), 2);
    assert_eq!(backward[0].name().as_str(), "input_gradient");
    assert_eq!(
        backward[0].data_type(),
        if bf16 {
            ElementDataType::BFloat16
        } else {
            ElementDataType::Binary32
        }
    );
    assert_eq!(
        fixture.output_names()?,
        [
            "backward_output.tensorpack",
            "gradient_snapshot.tensorpack",
            "report.json"
        ]
    );
    let report = fixture.report()?;
    assert!(report.contains("\"producer_verb\":\"backward\""));
    assert!(report.contains("\"type\":\"gradient_snapshot_v1\""));
    assert!(report.contains(&format!("\"parameter_generation_id\":\"{identity}\"")));
    assert!(report.contains(&format!("\"parameter_fingerprint_sha256\":\"{identity}\"")));
    assert!(report.contains("\"update_evidence\":null"));
    assert!(report.contains("\"source_state_configuration_sha256\":null"));
    assert!(report.contains("\"train_steps\":[]"));
    crate::training_fixture::require_compiled_source(&report)?;
    for role in ["input", "target"] {
        assert!(report.contains(&sha256_hex(&prior[role])));
    }
    for (role, bytes) in prior {
        assert_eq!(
            fs::read(fixture.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

#[rstest]
#[case::missing_target("missing_target", 2)]
#[case::missing_gradient("missing_gradient", 2)]
#[case::null_loss("null_loss", 2)]
#[case::initialization_role("initialization_role", 2)]
#[case::cache_import("cache_import", 2)]
#[case::cache_export("cache_export", 2)]
#[case::unpaired_diagnostic("unpaired_diagnostic", 2)]
#[case::reset_without_report("reset_without_report", 2)]
#[case::wrong_shape("wrong_shape", 2)]
#[case::input_nan("input_nan", 3)]
#[case::target_nan("target_nan", 3)]
#[case::container("container", 4)]
#[case::producer("producer", 4)]
#[case::reset_producer("reset_producer", 4)]
#[case::diagnostic("diagnostic", 1)]
#[case::missing_source_context("missing_source_context", 1)]
fn should_publish_no_partial_backward_when_closed_admission_or_execution_refuses(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: one graph-only backward request with an independently identified adjacent defect or invalid role.
    let mut fixture = new(false, false, false)?;
    mutate(&mut fixture, mutation)?;
    // When: the source-absence fixture uses the actual unbound adapter, not a bound executable.
    // Then: usage, numerical, container and unimplemented outcomes stay distinct and publish no successful snapshot.
    assert_refused_verb_without_publication(
        &fixture,
        "backward",
        SourceBinding::for_mutation(mutation),
        code,
    )?;
    Ok(())
}

fn mutate(fixture: &mut crate::fixture::Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    if kamerton_host_runner::test_support::apply_common_backward_refusal_mutation(
        mutation,
        &mut fixture.configuration,
        &mut fixture.outputs,
        |role, bytes| match bytes {
            Some(bytes) => {
                fixture.inputs.insert(role.into(), bytes.to_vec());
            }
            None => {
                fixture.inputs.remove(role);
            }
        },
    ) {
        return Ok(());
    }
    match mutation {
        "initialization_role" => {
            fixture
                .inputs
                .insert("initialization_record".into(), b"{}".to_vec());
        }
        _ => mutate_source(fixture, mutation)?,
    }
    Ok(())
}

fn mutate_source(
    fixture: &mut crate::fixture::Fixture,
    mutation: &str,
) -> Result<(), Box<dyn Error>> {
    match mutation {
        "wrong_shape" => {
            fixture
                .inputs
                .insert("input".into(), binary32_pack("input", &[4], &[1.0; 4])?);
        }
        "input_nan" => {
            fixture.inputs.insert(
                "input".into(),
                binary32_pack("input", &[2, 2], &[f32::NAN; 4])?,
            );
        }
        "target_nan" => {
            fixture.inputs.insert(
                "target".into(),
                binary32_pack("target", &[2, 2], &[f32::NAN; 4])?,
            );
        }
        "container" => {
            fixture
                .inputs
                .insert("parameters".into(), b"invalid".to_vec());
        }
        "missing_source_context" => {}
        _ => mutate_deferred(fixture, mutation)?,
    }
    Ok(())
}

fn mutate_deferred(
    fixture: &mut crate::fixture::Fixture,
    mutation: &str,
) -> Result<(), Box<dyn Error>> {
    match mutation {
        "producer" => {
            fixture
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
        }
        "reset_producer" => {
            fixture
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
            fixture
                .inputs
                .insert("last_reset_event".into(), b"{}".to_vec());
        }
        "diagnostic" => {
            fixture
                .inputs
                .insert("diagnostic_capture_selection".into(), b"{}".to_vec());
            fixture.outputs.push("diagnostic_capture".into());
        }
        _ => return Err("mutation".into()),
    }
    Ok(())
}

#[rstest]
#[case::backward("backward_output.tensorpack")]
#[case::gradient("gradient_snapshot.tensorpack")]
#[case::report("report.json")]
fn should_keep_existing_bytes_when_backward_publication_cannot_commit_its_complete_set(
    #[case] destination: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one occupied create-once destination in a complete backward invocation.
    let fixture = new(false, false, false)?;
    let path = fixture.root.join("outputs").join(destination);
    fs::write(&path, b"retained")?;
    // When: the executable reaches the existing all-member publication transaction.
    let process = run(&fixture, true)?;
    // Then: no sibling artifact/report is published and the retained bytes are unchanged.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, [destination]);
    assert_eq!(fs::read(path)?, b"retained");
    Ok(())
}

#[test]
fn should_publish_nothing_when_backward_source_identity_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a declared backward source whose bytes change after its request identity is captured.
    let fixture = new(false, false, false)?;
    fixture.write()?;
    fs::write(
        fixture.root.join("request.json"),
        fixture
            .request()
            .replace("\"verb\":\"forward\"", "\"verb\":\"backward\""),
    )?;
    fs::write(fixture.root.join("target.tensorpack"), b"changed")?;
    // When: the process authenticates all declared sources before the graph phase.
    let process = crate::training_fixture::run_written_verb(&fixture, "backward", true)?;
    // Then: checksum/extent failure is I/O and no output or report is committed.
    assert_eq!(process.status.code(), Some(4));
    assert!(fixture.output_names()?.is_empty());
    Ok(())
}

#[rstest]
#[case::changed_parameter_bytes(false)]
#[case::all_frozen_bytes(true)]
fn should_use_only_fingerprint_authority_when_backward_captures_later_parameters_without_a_producer(
    #[case] frozen: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: a real completed training update, including a frozen case with unchanged parameter bytes.
    let mut training = crate::training_fixture::new(false, false, false)?;
    if frozen {
        crate::train_fixture::freeze_all(&mut training);
    }
    assert_eq!(
        crate::training_fixture::run(&training, true)?.status.code(),
        Some(0)
    );
    let descriptor = String::from_utf8(output(&training, "next_optimizer_state")?)?;
    let generation = descriptor
        .split_once("\"parameter_generation_id\":\"")
        .ok_or("generation")?
        .1
        .split('"')
        .next()
        .ok_or("generation")?;
    let mut fixture = new(false, false, false)?;
    fixture
        .inputs
        .insert("parameters".into(), output(&training, "next_parameters")?);
    let identity = fingerprint(&fixture)?;
    // When: standalone backward captures those bare bytes without adopting any producer-report generation.
    assert_eq!(
        run(&fixture, true)?.status.code(),
        Some(0),
        "{}",
        fixture.report().unwrap_or_default()
    );
    // Then: the snapshot declares only graph-only fingerprint authority, never the distinct training generation.
    assert_ne!(identity, generation);
    let report = fixture.report()?;
    assert!(report.contains(&format!("\"parameter_generation_id\":\"{identity}\"")));
    assert!(!report.contains(generation));
    let mut authenticated = new(false, false, false)?;
    authenticated
        .inputs
        .insert("parameters".into(), fixture.inputs["parameters"].clone());
    authenticated.inputs.insert(
        "parameter_state_report".into(),
        training.report()?.into_bytes(),
    );
    assert_eq!(run(&authenticated, true)?.status.code(), Some(0));
    assert_eq!(authenticated.output_names()?.len(), 3);
    assert!(
        authenticated
            .report()?
            .contains(&format!("\"parameter_generation_id\":\"{generation}\""))
    );
    Ok(())
}
