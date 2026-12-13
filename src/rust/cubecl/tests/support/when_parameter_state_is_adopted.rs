//! Black-box parameter-state adoption: backward adopts the generation an optimizer update
//! produced for exactly its parameters, so one lineage continues across fresh processes; a
//! stale, unserved or invalid producer report is refused and never becomes graph-only capture.

use std::error::Error;
use std::process::Output;

use super::optimizer_update_cases::{VARIANTS, applied_chain, optimizer};
use super::process_fixture::string_member;
use super::training_chain::{StatePaths, TrainingChain};

const APPLY_1_REPORT: &str = "outputs/apply-1-report.json";

/// Asserts backward `step` exited with `code`, reported `message` and published no gradients.
fn assert_backward_refused(
    chain: &TrainingChain,
    step: usize,
    output: &Output,
    code: i32,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    let report = chain.report(&format!("outputs/backward-{step}-report.json"))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    let snapshot = format!("outputs/backward-{step}-gradient_snapshot.bin");
    assert!(!chain.directory.exists(&snapshot));
    Ok(())
}

/// Runs backward `step` from `state`, adopting apply `step - 1`'s report after the first step.
fn backward_from(
    chain: &TrainingChain,
    step: usize,
    state: &StatePaths,
) -> Result<String, Box<dyn Error>> {
    let report = format!("outputs/apply-{}-report.json", step - 1);
    let output = chain.backward(step, &state.parameters, (step > 1).then_some(&*report))?;
    let produced = chain.report(&format!("outputs/backward-{step}-report.json"))?;
    if output.status.code() != Some(0) {
        return Err(produced.into());
    }
    Ok(produced)
}

#[test]
fn should_continue_one_lineage_when_each_update_adopts_the_previous_producer_report()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: an initialized lineage, its initial generation and the golden freeze pattern.
        let chain = TrainingChain::initialized(&optimizer(variant))?;
        let record = chain.report("outputs/initialization_record.bin")?;
        let mut generation = string_member(&record, "parameter_generation_id").ok_or("record")?;
        let mut state = StatePaths::initial();
        for step in 1..=4 {
            // When: backward adopts the previous update and apply-optimizer consumes its gradients.
            let produced = backward_from(&chain, step, &state)?;
            let frozen: &[u64] = if step == 2 { &[5] } else { &[] };
            let output = chain.apply(step, &state, frozen)?;
            let report = chain.report(&format!("outputs/apply-{step}-report.json"))?;
            assert_eq!(output.status.code(), Some(0), "{variant} {step}: {report}");

            // Then: the gradients carry the adopted generation beside their own fingerprint, and
            // the update evidence continues it with one minted generation and one more count.
            let adopted = string_member(&produced, "parameter_generation_id");
            let fingerprint = string_member(&produced, "parameter_fingerprint_sha256");
            assert_eq!(adopted.as_deref(), Some(generation.as_str()));
            assert_eq!(step == 1, adopted == fingerprint, "{variant} {step}");
            let next = StatePaths::after(step);
            let descriptor = String::from_utf8(chain.read(&next.optimizer_state)?)?;
            let minted = string_member(&descriptor, "parameter_generation_id").ok_or("minted")?;
            let count = u64::try_from(step)?;
            let evidence =
                chain.update_evidence(step, &state, [&generation, &minted], [count - 1, count])?;
            assert!(report.contains(&evidence), "{variant} {step}: {report}");
            (generation, state) = (minted, next);
        }
    }
    Ok(())
}

#[test]
fn should_refuse_a_stale_parameter_state_report_without_graph_only_capture()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update whose report published other parameters than the initial ones.
    let chain = applied_chain("adamw32", &[])?;

    // When: backward 2 runs on the initial parameters with that report.
    let output = chain.backward(2, &StatePaths::initial().parameters, Some(APPLY_1_REPORT))?;

    // Then: the stale report is refused as a usage error and no gradients are published.
    assert_backward_refused(
        &chain,
        2,
        &output,
        2,
        "parameters differ from the producer's next_parameters",
    )
}

#[test]
fn should_adopt_a_train_step_producers_complete_bound_update_evidence() -> Result<(), Box<dyn Error>>
{
    // Given: one applied update whose report is relabelled as a train-step producer report.
    let chain = applied_chain("adamw32", &[])?;
    let report = chain.report(APPLY_1_REPORT)?;
    let relabelled = report.replacen("\"verb\":\"apply-optimizer\"", "\"verb\":\"train-step\"", 1);
    chain
        .directory
        .write("train-step-report.json", relabelled.as_bytes())?;

    // When: backward 2 adopts from it on that update's next parameters.
    let parameters = StatePaths::after(1).parameters;
    let output = chain.backward(2, &parameters, Some("train-step-report.json"))?;

    // Then: the recognized producer's complete evidence yields its published generation.
    let produced = chain.report("outputs/backward-2-report.json")?;
    assert_eq!(output.status.code(), Some(0), "{produced}");
    assert_eq!(
        string_member(&produced, "parameter_generation_id"),
        super::optimizer_update_cases::side_generation(&report, "after")
    );
    Ok(())
}

#[test]
fn should_refuse_a_contradiction_when_the_update_evidence_does_not_record_one_update()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update whose report claims two updates in its evidence.
    let chain = applied_chain("adamw32", &[])?;
    let report = chain.report(APPLY_1_REPORT)?;
    let altered = report.replacen("\"update_count\":\"1\"", "\"update_count\":\"2\"", 1);
    assert_ne!(altered, report);
    chain
        .directory
        .write("altered-report.json", altered.as_bytes())?;

    // When: backward 2 adopts from it on that update's next parameters.
    let parameters = StatePaths::after(1).parameters;
    let output = chain.backward(2, &parameters, Some("altered-report.json"))?;

    // Then: the well-formed count contradicts the producer's one update (exit 2).
    assert_backward_refused(
        &chain,
        2,
        &output,
        2,
        "update evidence does not record the producer's updates of its freeze selection",
    )
}

#[test]
fn should_refuse_last_reset_event_when_the_producer_is_not_reset_neurons()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update and an otherwise valid adoption that also names last_reset_event.
    let chain = applied_chain("adamw32", &[])?;
    let extra = [
        ("last_reset_event", "outputs/init-report.json".to_owned()),
        ("parameter_state_report", APPLY_1_REPORT.to_owned()),
    ];

    // When: backward 2 runs on that update's next parameters.
    let output = chain.backward_with(2, &StatePaths::after(1).parameters, &extra)?;

    // Then: the reset event is refused because only a reset producer report carries one.
    assert_backward_refused(
        &chain,
        2,
        &output,
        2,
        "last_reset_event accompanies only a reset-neurons parameter state report",
    )
}
