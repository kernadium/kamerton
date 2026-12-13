//! Actual train process composition, closed ordered sources, and whole-sequence publication.

use crate::fixture::{binary32_pack, records};
use crate::train_fixture::{freeze_all, new, run};
use crate::training_fixture::{TrainingMatrixCase, output, training_case::*};
use kamerton_cryptography::sha256_hex;
use rstest::rstest;
use std::{error::Error, fs};

#[rstest]
#[case::fp32_adamw(false, false, false)]
#[case::bf16_adamw(true, false, false)]
#[case::fp32_hybrid_ce(false, true, true)]
#[case::bf16_hybrid_ce(true, true, true)]
fn should_match_train_step_final_state_when_train_has_exactly_one_identical_pair(
    #[case] bf16: bool,
    #[case] hybrid: bool,
    #[case] ce: bool,
) -> Result<(), Box<dyn Error>> {
    // Given: actual ordinary init artifacts and identical original sources through both ordinary verbs.
    let train = new(bf16, hybrid, ce, 1)?;
    let step = crate::training_fixture::new(bf16, hybrid, ce)?;
    // When: train executes one private native step and train-step publishes its seven-artifact composition.
    assert_eq!(
        run(&train, false)?.status.code(),
        Some(0),
        "{}",
        train.report().unwrap_or_default()
    );
    assert_eq!(
        crate::training_fixture::run(&step, true)?.status.code(),
        Some(0)
    );
    // Then: all four state bytes are identical, while only train-step publishes graph/gradient artifacts.
    for role in &train.outputs {
        assert_eq!(output(&train, role)?, output(&step, role)?);
    }
    assert_eq!(train.output_names()?.len(), 5);
    assert_eq!(step.output_names()?.len(), 8);
    let report = train.report()?;
    assert!(report.contains("\"snapshots\":[]"));
    assert_eq!(report.matches("\"step_ordinal\":\"00000000\"").count(), 1);
    assert!(report.contains("\"name\":\"step_00000000_input\""));
    assert!(!report.contains("\"gradient_snapshot\""));
    Ok(())
}

#[rstest]
#[case::binary32_adamw(BINARY32_ADAMW)]
#[case::bfloat16_adamw(BFLOAT16_ADAMW)]
#[case::binary32_hybrid_cross_entropy(BINARY32_HYBRID_CROSS_ENTROPY)]
#[case::bfloat16_hybrid_cross_entropy(BFLOAT16_HYBRID_CROSS_ENTROPY)]
#[case::binary32_all_frozen(BINARY32_ALL_FROZEN)]
#[case::bfloat16_hybrid_all_frozen(BFLOAT16_HYBRID_ALL_FROZEN)]
fn should_publish_only_final_state_when_three_train_pairs_succeed_in_numeric_order(
    #[case] case: TrainingMatrixCase,
) -> Result<(), Box<dyn Error>> {
    // Given: three distinct source pairs and the same initial state in opposite JSON transport orders.
    let TrainingMatrixCase {
        bfloat16,
        hybrid,
        cross_entropy,
        freeze,
    } = case;
    let mut ordered = new(bfloat16, hybrid, cross_entropy, 3)?;
    let mut reversed = new(bfloat16, hybrid, cross_entropy, 3)?;
    if freeze.is_frozen() {
        freeze_all(&mut ordered);
        freeze_all(&mut reversed);
    }
    let before = ordered.inputs.clone();
    // When: both actual processes execute their private sequences and publish once after the final update.
    let process = run(&ordered, false)?;
    assert_eq!(
        process.status.code(),
        Some(0),
        "{}",
        ordered.report().unwrap_or_default()
    );
    assert!(process.stdout.is_empty() && process.stderr.is_empty());
    assert_eq!(run(&reversed, true)?.status.code(), Some(0));
    // Then: numeric ordering, complete final output identities, and source immutability do not depend on transport.
    let report = ordered.report()?;
    for role in &ordered.outputs {
        let bytes = output(&ordered, role)?;
        assert_eq!(bytes, output(&reversed, role)?);
        assert!(report.contains(&sha256_hex(&bytes)));
    }
    assert_eq!(ordered.output_names()?.len(), 5);
    assert_eq!(report.matches("\"step_ordinal\":").count(), 3);
    for ordinal in 0..3 {
        assert!(report.contains(&format!("\"step_ordinal\":\"{ordinal:08}\"")));
        for role in ["input", "target"] {
            assert!(report.contains(&sha256_hex(&before[&format!("step_{ordinal:08}_{role}")])));
        }
    }
    assert!(report.contains("\"snapshots\":[]"));
    let state = records(&output(&ordered, "next_optimizer_state_tensorpack")?)?;
    assert_eq!(
        state
            .iter()
            .find(|record| record.name().as_str() == "optimizer_state.update_count")
            .ok_or("count")?
            .payload(),
        3_u64.to_le_bytes()
    );
    if freeze.is_frozen() {
        assert_eq!(output(&ordered, "next_parameters")?, before["parameters"]);
    } else {
        assert_ne!(output(&ordered, "next_parameters")?, before["parameters"]);
    }
    for (role, bytes) in before {
        assert_eq!(
            fs::read(ordered.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

#[rstest]
#[case::empty("empty", 2)]
#[case::gap("gap", 2)]
#[case::missing_target("target", 2)]
#[case::ordinary_input("ordinary", 2)]
#[case::extra_output("output", 2)]
#[case::later_shape("shape", 2)]
#[case::later_nan("nan", 3)]
#[case::later_container("container", 4)]
#[case::producer("producer", 4)]
fn should_publish_no_partial_train_state_when_a_sequence_member_or_role_refuses(
    #[case] mutation: &str,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: a two-step request whose first numerical input is valid and an adjacent defect occurs later.
    let mut fixture = new(false, false, false, 2)?;
    mutate(&mut fixture, mutation)?;
    let before = fixture.inputs.clone();
    // When: the real process authenticates the sequence and attempts its private updates.
    let process = run(&fixture, false)?;
    // Then: failure never reports adopted private steps or publishes any of the four final-state siblings.
    assert_eq!(
        process.status.code(),
        Some(code),
        "{}",
        fixture.report().unwrap_or_default()
    );
    assert_eq!(fixture.output_names()?, ["report.json"]);
    let report = fixture.report()?;
    assert!(report.contains("\"train_steps\":[]"));
    assert!(report.contains("\"update_evidence\":null"));
    for (role, bytes) in before {
        assert_eq!(
            fs::read(fixture.root.join(format!("{role}.tensorpack")))?,
            bytes
        );
    }
    Ok(())
}

fn mutate(fixture: &mut crate::fixture::Fixture, mutation: &str) -> Result<(), Box<dyn Error>> {
    match mutation {
        "empty" => fixture.inputs.retain(|name, _| !name.starts_with("step_")),
        "gap" => {
            for role in ["input", "target"] {
                let bytes = fixture
                    .inputs
                    .remove(&format!("step_00000001_{role}"))
                    .ok_or("pair")?;
                fixture
                    .inputs
                    .insert(format!("step_00000002_{role}"), bytes);
            }
        }
        "target" => {
            fixture.inputs.remove("step_00000001_target");
        }
        "ordinary" => {
            fixture.inputs.insert(
                "input".into(),
                fixture.inputs["step_00000000_input"].clone(),
            );
        }
        "output" => fixture.outputs.push("gradient_snapshot".into()),
        _ => mutate_source(fixture, mutation)?,
    }
    Ok(())
}

fn mutate_source(
    fixture: &mut crate::fixture::Fixture,
    mutation: &str,
) -> Result<(), Box<dyn Error>> {
    let bytes = match mutation {
        "shape" => binary32_pack("input", &[4], &[1.0; 4])?,
        "nan" => binary32_pack("input", &[2, 2], &[f32::NAN; 4])?,
        "container" => vec![b'x'; fixture.inputs["step_00000001_input"].len()],
        "producer" => {
            fixture
                .inputs
                .insert("parameter_state_report".into(), b"{}".to_vec());
            return Ok(());
        }
        _ => return Err("mutation".into()),
    };
    fixture.inputs.insert("step_00000001_input".into(), bytes);
    Ok(())
}

#[rstest]
#[case::parameters("next_parameters.tensorpack")]
#[case::late_member("next_neuron_reset_ledger.tensorpack")]
#[case::report("report.json")]
fn should_preserve_existing_destination_when_train_cannot_publish_its_complete_final_set(
    #[case] destination: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: one create-once destination is already occupied before a two-step train publication.
    let fixture = new(false, false, false, 2)?;
    let path = fixture.root.join("outputs").join(destination);
    fs::write(&path, b"retained")?;
    // When: the actual process tries to commit the complete final state and report.
    let process = run(&fixture, false)?;
    // Then: no sibling state or report is adopted, and the existing artifact is not overwritten.
    assert_eq!(process.status.code(), Some(4));
    assert_eq!(fixture.output_names()?, [destination]);
    assert_eq!(fs::read(path)?, b"retained");
    Ok(())
}

#[test]
fn should_publish_nothing_when_a_later_train_input_does_not_authenticate()
-> Result<(), Box<dyn Error>> {
    // Given: a complete two-step request with a later file changed after its reference was recorded.
    let fixture = new(false, false, false, 2)?;
    crate::train_fixture::write(&fixture, false)?;
    fs::write(
        fixture.root.join("step_00000001_input.tensorpack"),
        b"corrupt",
    )?;
    // When: all declared artifact identities are authenticated before private state execution.
    let process = crate::training_fixture::run_written_verb(&fixture, "train", false)?;
    // Then: the failed authentication is I/O and cannot publish even an operation-success report.
    assert_eq!(process.status.code(), Some(4));
    assert!(fixture.output_names()?.is_empty());
    Ok(())
}

#[rstest]
#[case::missing_producer(false, 2)]
#[case::authenticated_producer(true, 0)]
fn should_require_producer_authority_when_train_resumes_frozen_later_state(
    #[case] producer: bool,
    #[case] code: i32,
) -> Result<(), Box<dyn Error>> {
    // Given: three completed frozen updates whose parameter bytes still equal their initialization.
    let mut first = new(false, false, false, 3)?;
    freeze_all(&mut first);
    assert_eq!(run(&first, false)?.status.code(), Some(0));
    let mut resumed = new(false, false, false, 1)?;
    for role in [
        "parameters",
        "optimizer_state",
        "optimizer_state_tensorpack",
        "neuron_reset_ledger",
    ] {
        resumed
            .inputs
            .insert(role.into(), output(&first, &format!("next_{role}"))?);
    }
    if producer {
        resumed.inputs.insert(
            "parameter_state_report".into(),
            first.report()?.into_bytes(),
        );
    }
    // When: a new process supplies or omits the actual producer report.
    let process = run(&resumed, false)?;
    // Then: unchanged parameter bytes cannot authorize the advanced state, and no new outputs are adopted.
    assert_eq!(
        process.status.code(),
        Some(code),
        "{}",
        resumed.report().unwrap_or_default()
    );
    assert_eq!(resumed.inputs["parameters"], first.inputs["parameters"]);
    if producer {
        assert_eq!(resumed.output_names()?.len(), 5);
    } else {
        assert_eq!(resumed.output_names()?, ["report.json"]);
        assert!(resumed.report()?.contains("\"train_steps\":[]"));
        assert!(resumed.report()?.contains("\"update_evidence\":null"));
    }
    Ok(())
}
