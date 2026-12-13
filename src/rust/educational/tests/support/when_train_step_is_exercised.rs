//! Executable ordinary initialized train-step success, lineage refusal and atomicity laws.

use crate::fixture::{binary32_pack, records};
use crate::training_fixture::{
    SourceBinding, TrainingMatrixCase, assert_refused_verb_without_publication, new, output, run,
    training_case::*,
};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::binary32_adamw(BINARY32_ADAMW)]
#[case::bfloat16_adamw(BFLOAT16_ADAMW)]
#[case::binary32_hybrid_cross_entropy(BINARY32_HYBRID_CROSS_ENTROPY)]
#[case::bfloat16_hybrid_cross_entropy(BFLOAT16_HYBRID_CROSS_ENTROPY)]
#[case::binary32_all_frozen(BINARY32_ALL_FROZEN)]
#[case::bfloat16_hybrid_all_frozen(BFLOAT16_HYBRID_ALL_FROZEN)]
fn should_publish_one_complete_train_step_when_ordinary_initial_state_authenticates(
    #[case] case: TrainingMatrixCase,
) -> Result<(), Box<dyn Error>> {
    // Given: actual ordinary init output, original source tensors and an explicit freeze selection.
    let TrainingMatrixCase {
        bfloat16,
        hybrid,
        cross_entropy,
        freeze,
    } = case;
    let mut fixture = new(bfloat16, hybrid, cross_entropy)?;
    if freeze.is_frozen() {
        crate::train_fixture::freeze_all(&mut fixture);
    }
    let prior = fixture.inputs.clone();
    // When: the real executable composes forward, backward, optimizer and one seven-output transaction.
    let process = run(&fixture, true)?;
    // Then: output is the incoming prediction, every artifact authenticates, and update evidence advances once.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert!(process.stdout.is_empty() && process.stderr.is_empty());
    assert_eq!(output(&fixture, "output")?, fixture.expected_output);
    let backward = records(&output(&fixture, "backward_output")?)?;
    assert_eq!(backward.len(), 2);
    let loss = backward
        .iter()
        .find(|record| record.name().as_str() == "loss")
        .ok_or("loss")?;
    let expected_loss = records(fixture.expected_loss.as_ref().ok_or("expected loss")?)?;
    assert_eq!(loss, &expected_loss[0]);
    let state = records(&output(&fixture, "next_optimizer_state_tensorpack")?)?;
    assert_eq!(
        state
            .iter()
            .find(|record| record.name().as_str() == "optimizer_state.update_count")
            .ok_or("count")?
            .payload(),
        1_u64.to_le_bytes()
    );
    let report = fixture.report()?;
    assert!(report.contains("\"type\":\"gradient_snapshot_v1\""));
    assert!(report.contains("\"source_state_configuration_sha256\":\""));
    crate::training_fixture::require_compiled_source(&report)?;
    assert!(report.contains(&sha256_hex(prior.get("input").ok_or("input")?)));
    assert!(report.contains(&sha256_hex(prior.get("freeze_selection").ok_or("freeze")?)));
    for role in &fixture.outputs {
        assert!(report.contains(&sha256_hex(&output(&fixture, role)?)));
    }
    assert_eq!(fixture.output_names()?.len(), 8);
    assert_eq!(
        output(&fixture, "next_neuron_reset_ledger")?,
        prior["neuron_reset_ledger"]
    );
    if freeze.is_frozen() {
        assert_eq!(output(&fixture, "next_parameters")?, prior["parameters"]);
    } else {
        assert_ne!(output(&fixture, "next_parameters")?, prior["parameters"]);
    }
    assert_ne!(
        output(&fixture, "next_optimizer_state")?,
        prior["optimizer_state"]
    );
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
#[case::missing_initialization("missing_initialization", 2)]
#[case::missing_output("missing_output", 2)]
#[case::freeze_duplicate("freeze_duplicate", 2)]
#[case::freeze_out_of_range("freeze_out_of_range", 2)]
#[case::freeze_noncanonical("freeze_noncanonical", 4)]
#[case::wrong_initial_parameters("wrong_initial_parameters", 2)]
#[case::malformed_descriptor("malformed_descriptor", 4)]
#[case::malformed_initialization("malformed_initialization", 4)]
#[case::input_nan("input_nan", 3)]
#[case::target_nan("target_nan", 3)]
#[case::missing_source_context("missing_source_context", 1)]
#[case::malformed_producer("malformed_producer_authority", 4)]
fn should_publish_no_partial_train_step_when_admission_or_execution_refuses(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: a valid initial training request with one independently identified adjacent defect.
    let mut fixture = new(false, false, false)?;
    mutate(&mut fixture, mutation)?;
    // When: genuine source absence uses the unbound adapter; other defects use the compiled process.
    // Then: only a truthful failure report is committed, without successful update/snapshot evidence.
    let report = assert_refused_verb_without_publication(
        &fixture,
        "train-step",
        SourceBinding::for_mutation(mutation),
        code,
    )?;
    if mutation == "missing_source_context" {
        let descriptor = String::from_utf8(fixture.inputs["optimizer_state"].clone())?;
        let source = crate::reset_fixture::text_field(&descriptor, "configuration_sha256")?;
        assert!(report.contains(&format!(
            "\"source_state_configuration_sha256\":\"{source}\""
        )));
    }
    Ok(())
}

fn mutate(fixture: &mut crate::fixture::Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "missing_target" => {
            fixture.inputs.remove("target");
        }
        "missing_initialization" => {
            fixture.inputs.remove("initialization_record");
        }
        "missing_output" => fixture.outputs.retain(|role| role != "gradient_snapshot"),
        "freeze_duplicate" => {
            fixture.inputs.insert(
                "freeze_selection".into(),
                br#"{"frozen_cohort_ordinals":["0","0"]}"#.to_vec(),
            );
        }
        "freeze_out_of_range" => {
            fixture.inputs.insert(
                "freeze_selection".into(),
                br#"{"frozen_cohort_ordinals":["16"]}"#.to_vec(),
            );
        }
        "freeze_noncanonical" => {
            fixture.inputs.insert(
                "freeze_selection".into(),
                b"{\"frozen_cohort_ordinals\":[]}\n".to_vec(),
            );
        }
        _ => mutate_execution(fixture, mutation)?,
    }
    Ok(())
}

fn mutate_execution(
    fixture: &mut crate::fixture::Fixture,
    mutation: &str,
) -> Result<(), Box<dyn Error>> {
    match mutation {
        "wrong_initial_parameters" => {
            fixture
                .inputs
                .insert("parameters".into(), binary32_pack("wrong", &[1], &[0.0])?);
        }
        "malformed_descriptor" => {
            fixture
                .inputs
                .insert("optimizer_state".into(), b"{}".to_vec());
        }
        "malformed_initialization" => {
            fixture
                .inputs
                .insert("initialization_record".into(), b"{}".to_vec());
        }
        "input_nan" | "target_nan" => {
            let role = if mutation == "input_nan" {
                "input"
            } else {
                "target"
            };
            fixture
                .inputs
                .insert(role.into(), binary32_pack(role, &[2, 2], &[f32::NAN; 4])?);
        }
        "malformed_producer_authority" => {
            fixture
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
        }
        "missing_source_context" => {}
        _ => return Err("unknown mutation".into()),
    }
    Ok(())
}

#[rstest]
#[case::next_parameters("next_parameters.tensorpack")]
#[case::late_member("next_neuron_reset_ledger.tensorpack")]
#[case::report("report.json")]
fn should_leave_existing_bytes_unchanged_when_train_step_publication_is_occupied(
    #[case] occupied: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one occupied create-once destination in an otherwise complete train-step request.
    let fixture = new(false, false, false)?;
    fs::write(
        fixture.root.join("outputs").join(occupied),
        b"retained original",
    )?;
    // When: all numerical phases reach the existing publication transaction.
    let process = run(&fixture, true)?;
    // Then: no sibling output is partially committed and the original destination is not replaced.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, [occupied]);
    assert_eq!(
        fs::read(fixture.root.join("outputs").join(occupied))?,
        b"retained original"
    );
    Ok(())
}

#[rstest]
#[case::without_producer(false, 2)]
#[case::authenticated_producer(true, 0)]
fn should_require_producer_authority_when_train_step_resumes_frozen_later_state(
    #[case] producer: bool,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: a successful all-frozen transaction whose parameter bytes still equal initialization.
    let mut frozen_producer = new(false, false, false)?;
    // Derived: this fixture has 2*2 + 2*(2+3) + 2 = 16 complete update cohorts.
    let ordinals = (0..16)
        .map(|value| format!("\"{value}\""))
        .collect::<Vec<_>>()
        .join(",");
    frozen_producer.inputs.insert(
        "freeze_selection".into(),
        format!("{{\"frozen_cohort_ordinals\":[{ordinals}]}}").into_bytes(),
    );
    assert_eq!(run(&frozen_producer, true)?.status.code(), Some(0));
    let mut resumed = new(false, false, false)?;
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        resumed.inputs.insert(
            role.into(),
            output(&frozen_producer, &format!("next_{role}"))?,
        );
    }
    if producer {
        resumed.inputs.insert(
            "parameter_state_report".into(),
            frozen_producer.report()?.into_bytes(),
        );
    }
    // When: another process supplies or omits the actual producer report.
    let process = run(&resumed, true)?;
    // Then: identical parameter bytes never erase the advanced transaction identity or authorize a stale resume.
    assert_eq!(process.status.code(), Some(code));
    if producer {
        assert_eq!(resumed.output_names()?.len(), 8);
    } else {
        assert_eq!(resumed.output_names()?, ["report.json"]);
        assert!(resumed.report()?.contains("\"update_evidence\":null"));
    }
    assert_eq!(
        resumed.inputs["parameters"],
        frozen_producer.inputs["parameters"]
    );
    Ok(())
}

#[test]
fn should_publish_nothing_when_train_step_input_checksum_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a valid declared initial state whose actual descriptor bytes change after request writing.
    let fixture = new(false, false, false)?;
    fixture.write()?;
    fs::write(
        fixture.root.join("request.json"),
        fixture
            .request()
            .replace("\"verb\":\"forward\"", "\"verb\":\"train-step\""),
    )?;
    fs::write(fixture.root.join("optimizer_state.tensorpack"), b"corrupt")?;
    // When: the executable authenticates every required state member before decoding or numerical work.
    let process = crate::training_fixture::run_written(&fixture, true)?;
    // Then: checksum/extent failure is I/O, without any reached-operation or successful update report.
    assert_eq!(process.status.code(), Some(4));
    assert!(fixture.output_names()?.is_empty());
    Ok(())
}

#[rstest]
#[case::historical_bytes("parameters", 2)]
#[case::model_identity("model", 2)]
#[case::record_encoding("encoding", 4)]
fn should_refuse_authenticated_adjacent_state_when_initial_lineage_does_not_match(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: valid initialized bytes with a fully re-authenticated but semantically wrong adjacent state.
    let mut fixture = new(false, false, false)?;
    match mutation {
        "parameters" => {
            let original = records(&fixture.inputs["parameters"])?;
            let changed = original
                .into_iter()
                .map(|record| {
                    let mut payload = record.payload().to_vec();
                    payload[0] ^= 1;
                    kamerton_tensorpack::TensorRecord::new(
                        record.name().clone(),
                        record.data_type(),
                        record.dimensions().to_vec(),
                        payload,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            fixture.inputs.insert(
                "parameters".into(),
                kamerton_tensorpack::encode_tensorpack(changed)?,
            );
        }
        "model" => {
            let model = kamerton_educational::configuration::AdmittedConfiguration::admit(
                fixture.configuration.as_bytes(),
                fixture.configuration.len() as u64,
                &sha256_hex(fixture.configuration.as_bytes()),
            )?;
            let model_sha =
                kamerton_educational::configuration::model_sha256(model.model_configuration())?;
            let record = String::from_utf8(fixture.inputs["initialization_record"].clone())?;
            fixture.inputs.insert(
                "initialization_record".into(),
                record.replace(&model_sha, &"a".repeat(64)).into_bytes(),
            );
        }
        "encoding" => fixture
            .inputs
            .get_mut("initialization_record")
            .ok_or("record")?
            .push(b'\n'),
        _ => return Err("mutation".into()),
    }
    // When: the process authenticates actual bytes and then admits model and historical initialization lineage.
    let process = run(&fixture, true)?;
    // Then: semantic mismatches are usage, noncanonical JSON is I/O, and no output siblings are published.
    assert_eq!(
        process.status.code(),
        Some(code),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    Ok(())
}
