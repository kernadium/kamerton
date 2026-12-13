//! Actual backward/train-step producer artifacts consumed by the isolated optimizer route.

use crate::fixture::Fixture;
use crate::training_fixture::{
    FreezeMode, TrainingMatrixCase, new, output, run, run_verb, training_case::*,
};
use rstest::rstest;
use std::{error::Error, fs};

const STATE_OUTPUTS: [&str; 4] = [
    "next_parameters",
    "next_optimizer_state",
    "next_optimizer_state_tensorpack",
    "next_neuron_reset_ledger",
];

pub(super) fn fixture(
    case: TrainingMatrixCase,
    backward: bool,
) -> Result<(Fixture, Fixture), Box<dyn Error>> {
    let mut producer = new(case.bfloat16, case.hybrid, case.cross_entropy)?;
    if case.freeze.is_frozen() {
        let ordinals = (0..16)
            .map(|ordinal| format!("\"{ordinal}\""))
            .collect::<Vec<_>>()
            .join(",");
        producer.inputs.insert(
            "freeze_selection".into(),
            format!("{{\"frozen_cohort_ordinals\":[{ordinals}]}}").into_bytes(),
        );
    }
    let mut consumer = new(case.bfloat16, case.hybrid, case.cross_entropy)?;
    consumer.inputs = producer.inputs.clone();
    consumer.outputs = STATE_OUTPUTS.map(str::to_owned).to_vec();
    if backward {
        producer
            .inputs
            .retain(|role, _| ["parameters", "input", "target"].contains(&role.as_str()));
        producer.outputs = ["backward_output", "gradient_snapshot"]
            .map(str::to_owned)
            .to_vec();
    }
    let produced = if backward {
        run_verb(&producer, "backward", true)?
    } else {
        run(&producer, true)?
    };
    if produced.status.code() != Some(0) {
        return Err(producer.report()?.into());
    }
    consumer.inputs.remove("input");
    consumer.inputs.remove("target");
    consumer.inputs.insert(
        "gradient_snapshot".into(),
        output(&producer, "gradient_snapshot")?,
    );
    consumer.inputs.insert(
        "gradient_snapshot_report".into(),
        producer.report()?.into_bytes(),
    );
    Ok((producer, consumer))
}

#[rstest]
#[case::fp32_adamw_mse(false, false, false, false, false)]
#[case::bf16_adamw_ce(true, false, true, false, false)]
#[case::fp32_hybrid_ce(false, true, true, false, false)]
#[case::bf16_hybrid_mse(true, true, false, false, false)]
#[case::fp32_frozen(false, false, false, true, false)]
#[case::bf16_hybrid_frozen_reversed(true, true, false, true, true)]
fn should_equal_composed_transaction_when_apply_consumes_authenticated_snapshot(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] ce: bool,
    #[case] frozen: bool,
    #[case] reverse: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual train-step snapshot and independently retained pre-update state, with no input/target batch.
    let case = TrainingMatrixCase {
        bfloat16: bf16,
        hybrid,
        cross_entropy: ce,
        freeze: FreezeMode::from_bool(frozen),
    };
    let (producer, mut consumer) = fixture(case, false)?;
    if reverse {
        consumer.outputs.reverse();
    }
    let prior = consumer.inputs.clone();
    // When: the isolated optimizer executes once from the same authenticated transaction identities.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: all four artifacts, including engine-derived generation, equal the monolithic route.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        consumer.report().unwrap_or_default()
    );
    for role in STATE_OUTPUTS {
        assert_eq!(output(&consumer, role)?, output(&producer, role)?, "{role}");
    }
    assert_eq!(consumer.output_names()?.len(), 5);
    let report = consumer.report()?;
    assert!(report.contains("\"snapshots\":[]"));
    assert!(report.contains("\"update_evidence\":{\"after\":"));
    assert!(report.contains("\"source_state_configuration_sha256\":\""));
    for (role, bytes) in prior {
        assert_eq!(
            fs::read(consumer.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

#[test]
fn should_equal_train_step_when_independent_backward_supplies_gradients()
-> Result<(), Box<dyn Error>> {
    // Given: a real standalone backward producer and matching independent monolithic fixture.
    let (_, consumer) = fixture(BINARY32_ADAMW, true)?;
    let reference = new(false, false, false)?;
    assert_eq!(run(&reference, true)?.status.code(), Some(0));
    // When: the optimizer consumes backward output without any graph tensors.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: phase composition preserves exact state and transaction generation.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        consumer.report().unwrap_or_default()
    );
    for role in STATE_OUTPUTS {
        assert_eq!(output(&consumer, role)?, output(&reference, role)?);
    }
    Ok(())
}

#[rstest]
#[case::missing_gradient("missing_gradient", 2)]
#[case::missing_report("missing_report", 2)]
#[case::batch_input("batch_input", 2)]
#[case::configuration("configuration", 2)]
#[case::producer_verb("producer_verb", 2)]
#[case::snapshot_verb("snapshot_verb", 2)]
#[case::generation("generation", 2)]
#[case::fingerprint("fingerprint", 2)]
#[case::inventory("inventory", 4)]
#[case::unknown_field("unknown_field", 4)]
#[case::failed_producer("failed_producer", 2)]
#[case::contract_version("contract_version", 4)]
#[case::trailing_report("trailing_report", 4)]
#[case::truncated_gradient("truncated_gradient", 2)]
#[case::last_reset("last_reset", 2)]
fn should_refuse_without_state_outputs_when_apply_authority_is_mutated(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: one real producer whose consumer carries exactly one authority mutation.
    let (_, mut consumer) = fixture(BINARY32_ADAMW, false)?;
    mutate(&mut consumer, mutation)?;
    // When: the actual executable authenticates and joins state before attempting an update.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: the exact refusal is reported, with no partial parameter or state publication.
    assert_eq!(
        process.status.code(),
        Some(code),
        "{}",
        consumer.report().unwrap_or_default()
    );
    assert_eq!(consumer.output_names()?, vec!["report.json"]);
    assert!(
        consumer
            .report()?
            .contains("\"source_state_configuration_sha256\":null")
    );
    Ok(())
}

fn mutate(fixture: &mut Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "missing_gradient" => {
            fixture.inputs.remove("gradient_snapshot");
        }
        "missing_report" => {
            fixture.inputs.remove("gradient_snapshot_report");
        }
        "batch_input" => {
            fixture.inputs.insert("input".into(), vec![0]);
        }
        "configuration" => {
            fixture.configuration = fixture
                .configuration
                .replace("\"batch_size\":2", "\"batch_size\":3");
        }
        "contract_version" => {
            let bytes = fixture
                .inputs
                .get_mut("gradient_snapshot_report")
                .ok_or("report")?;
            let text = String::from_utf8(bytes.clone())?;
            *bytes = text
                .replacen(
                    "\"contract_id\":\"kamerton:engine_protocol:1.0\"",
                    "\"contract_id\":\"kamerton:engine_protocol:2.0\"",
                    1,
                )
                .into_bytes();
        }
        "last_reset" => {
            fixture
                .inputs
                .insert("last_reset_event".into(), b"{}".to_vec());
        }
        "truncated_gradient" => {
            fixture
                .inputs
                .get_mut("gradient_snapshot")
                .ok_or("gradient")?
                .pop();
        }
        _ => {
            let bytes = fixture
                .inputs
                .get_mut("gradient_snapshot_report")
                .ok_or("report")?;
            let text = String::from_utf8(bytes.clone())?;
            let changed = mutate_report(&text, mutation)?;
            assert_ne!(text, changed);
            *bytes = changed.into_bytes();
        }
    }
    Ok(())
}

fn mutate_report(text: &str, mutation: &str) -> Result<String, Box<dyn Error>> {
    Ok(match mutation {
        "producer_verb" => text.replace("\"verb\":\"train-step\"", "\"verb\":\"forward\""),
        "snapshot_verb" => text.replace(
            "\"producer_verb\":\"train-step\"",
            "\"producer_verb\":\"forward\"",
        ),
        "failed_producer" => text.replace("\"status\":\"success\"", "\"status\":\"failed\""),
        "unknown_field" => text.replacen('{', "{\"added\":null,", 1),
        "trailing_report" => format!("{text}\n"),
        "generation" => replace_digest(text, "parameter_generation_id")?,
        "fingerprint" => replace_digest(text, "parameter_fingerprint_sha256")?,
        "inventory" => replace_digest(text, "records_sha256")?,
        _ => return Err("unknown mutation".into()),
    })
}

fn replace_digest(text: &str, name: &str) -> Result<String, Box<dyn Error>> {
    let prefix = format!("\"{name}\":\"");
    let start = text.find(&prefix).ok_or("digest")? + prefix.len();
    let mut changed = text.to_owned();
    changed.replace_range(start..start + 64, &"f".repeat(64));
    Ok(changed)
}

#[test]
fn should_rederive_inventory_when_report_records_and_digest_are_forged_together()
-> Result<(), Box<dyn Error>> {
    // Given: authenticated real gradients, but an internally consistent empty report inventory.
    let (_, mut consumer) = fixture(BINARY32_ADAMW, true)?;
    let report = String::from_utf8(consumer.inputs["gradient_snapshot_report"].clone())?;
    let start = report.find("\"records\":[").ok_or("records")? + "\"records\":".len();
    let end = report[start..]
        .find(",\"records_sha256\"")
        .ok_or("inventory digest")?
        + start;
    let mut forged = report.clone();
    forged.replace_range(start..end, "[]");
    let prefix = "\"records_sha256\":\"";
    let start = forged.find(prefix).ok_or("digest")? + prefix.len();
    forged.replace_range(start..start + 64, &kamerton_cryptography::sha256_hex(b"[]"));
    consumer
        .inputs
        .insert("gradient_snapshot_report".into(), forged.into_bytes());
    // When: the consumer joins the report to the independently decoded TensorPack record rows.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: self-consistent forged metadata cannot replace the actual inventory authority.
    assert_eq!(process.status.code(), Some(4), "{}", consumer.report()?);
    assert!(
        consumer
            .report()?
            .contains("gradient record inventory differs from authenticated payload")
    );
    assert_eq!(consumer.output_names()?, vec!["report.json"]);
    Ok(())
}

#[test]
fn should_preserve_artifacts_when_apply_publication_destination_is_occupied()
-> Result<(), Box<dyn Error>> {
    // Given: valid authenticated inputs and one create-once destination owned by an earlier writer.
    let (_, consumer) = fixture(BINARY32_ADAMW, false)?;
    let occupied = consumer
        .root
        .join("outputs/next_optimizer_state.tensorpack");
    fs::write(&occupied, b"existing-state")?;
    let prior = consumer.inputs.clone();
    // When: apply attempts its four-output atomic publication.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: refusal preserves that object and every input; no partial outputs or report appear.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fs::read(occupied)?, b"existing-state");
    assert_eq!(
        consumer.output_names()?,
        vec!["next_optimizer_state.tensorpack"]
    );
    for (role, bytes) in prior {
        assert_eq!(
            fs::read(consumer.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

#[test]
fn should_authenticate_report_bytes_when_declared_digest_does_not_match()
-> Result<(), Box<dyn Error>> {
    // Given: the ordinary envelope authenticates one report, but its stored bytes are changed afterwards.
    let (_, consumer) = fixture(BINARY32_ADAMW, false)?;
    consumer.write()?;
    fs::write(
        consumer.root.join("request.json"),
        consumer
            .request()
            .replace("\"verb\":\"forward\"", "\"verb\":\"apply-optimizer\""),
    )?;
    fs::write(
        consumer.root.join("gradient_snapshot_report.tensorpack"),
        b"{}",
    )?;
    // When: the actual executable reads the report through ordinary input authentication.
    let process = crate::training_fixture::run_written_verb(&consumer, "apply-optimizer", false)?;
    // Then: the format/authentication exit occurs before a report or numerical output can be committed.
    assert_eq!(process.status.code(), Some(4));
    assert!(consumer.output_names()?.is_empty());
    Ok(())
}

#[test]
fn should_refuse_nonfinite_gradients_when_snapshot_and_producer_digests_match()
-> Result<(), Box<dyn Error>> {
    // Given: a structurally valid, reauthenticated producer fixture carrying a nonfinite FP32 gradient.
    let (_, mut consumer) = fixture(BINARY32_ADAMW, true)?;
    let original = consumer
        .inputs
        .get("gradient_snapshot")
        .ok_or("gradient")?
        .clone();
    let mut records = crate::fixture::records(&original)?;
    let record = &records[0];
    let mut payload = record.payload().to_vec();
    payload[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
    records[0] = kamerton_tensorpack::TensorRecord::new(
        record.name().clone(),
        record.data_type(),
        record.dimensions().to_vec(),
        payload,
    )?;
    let changed = kamerton_tensorpack::encode_tensorpack(records)?;
    let report = String::from_utf8(consumer.inputs["gradient_snapshot_report"].clone())?.replace(
        &kamerton_cryptography::sha256_hex(&original),
        &kamerton_cryptography::sha256_hex(&changed),
    );
    consumer.inputs.insert("gradient_snapshot".into(), changed);
    consumer
        .inputs
        .insert("gradient_snapshot_report".into(), report.into_bytes());
    // When: the snapshot passes byte identity and inventory joins and reaches numeric admission.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: nonfinite is exit three, no state is published, and the exact numerical reason is retained.
    let descriptor = String::from_utf8(consumer.inputs["optimizer_state"].clone())?;
    let source = crate::reset_fixture::text_field(&descriptor, "configuration_sha256")?;
    assert!(consumer.report()?.contains(&format!(
        "\"source_state_configuration_sha256\":\"{source}\""
    )));
    assert_eq!(
        process.status.code(),
        Some(3),
        "{}",
        consumer.report().unwrap_or_default()
    );
    assert!(
        consumer
            .report()?
            .contains("gradient snapshot contains nonfinite values")
    );
    assert_eq!(consumer.output_names()?, vec!["report.json"]);
    Ok(())
}

#[test]
fn should_adopt_later_generation_when_frozen_parameters_keep_the_same_fingerprint()
-> Result<(), Box<dyn Error>> {
    // Given: real all-frozen next state, plus a synthetic backward-report fixture binding its later generation.
    let (prior, _) = fixture(BINARY32_ALL_FROZEN, false)?;
    let (_, mut consumer) = fixture(BINARY32_ADAMW, true)?;
    let descriptor = String::from_utf8(output(&prior, "next_optimizer_state")?)?;
    let prefix = "\"parameter_generation_id\":\"";
    let start = descriptor.find(prefix).ok_or("generation")? + prefix.len();
    let generation = &descriptor[start..start + 64];
    let report = String::from_utf8(consumer.inputs["gradient_snapshot_report"].clone())?;
    let start = report.find(prefix).ok_or("snapshot generation")? + prefix.len();
    let mut bound = report.clone();
    bound.replace_range(start..start + 64, generation);
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        consumer
            .inputs
            .insert(role.into(), output(&prior, &format!("next_{role}"))?);
    }
    consumer
        .inputs
        .insert("gradient_snapshot_report".into(), bound.into_bytes());
    // When: apply adopts the authenticated snapshot generation without recreating it from unchanged bytes.
    let process = run_verb(&consumer, "apply-optimizer", false)?;
    // Then: this is update two, not fresh-state capture; a new successor generation is committed.
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        consumer.report().unwrap_or_default()
    );
    let after = String::from_utf8(output(&consumer, "next_optimizer_state")?)?;
    assert!(!after.contains(generation));
    let records = crate::fixture::records(&output(&consumer, "next_optimizer_state_tensorpack")?)?;
    let count = records
        .iter()
        .find(|record| record.name().as_str() == "optimizer_state.update_count")
        .ok_or("count")?;
    assert_eq!(count.payload(), 2_u64.to_le_bytes());
    assert!(consumer.report()?.contains(generation));
    Ok(())
}
