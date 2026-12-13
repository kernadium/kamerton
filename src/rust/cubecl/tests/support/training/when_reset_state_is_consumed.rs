//! Black-box consumers of a reset: backward adopts the reset producer's post-reset generation with
//! its event, and apply-optimizer binds that event while the ledger has entries, so one lineage
//! continues through a reset across fresh processes.

use std::error::Error;
use std::process::Output;

use kamerton_cryptography::sha256_hex;

use super::neuron_reset_cases::generation;
use super::optimizer_update_cases::{VARIANTS, applied_chain, assert_refused};
use super::process_fixture::string_member;
use super::reset_chain::reset_paths;
use super::training_chain::{StatePaths, TrainingChain};

const APPLY_1_REPORT: &str = "outputs/apply-1-report.json";
const APPLY_2_REPORT: &str = "outputs/apply-2-report.json";
const BACKWARD_2_REPORT: &str = "outputs/backward-2-report.json";

/// A lineage with one update and one reset of cohort (1, 2) after it.
fn reset_after_update(variant: &str) -> Result<TrainingChain, Box<dyn Error>> {
    let chain = applied_chain(variant, &[])?;
    let report = ("parameter_state_report", APPLY_1_REPORT.to_owned());
    let output = chain.reset(1, &StatePaths::after(1), &[(1, 2)], &[report])?;
    if output.status.code() != Some(0) {
        return Err(chain.report(&reset_paths(1).1)?.into());
    }
    Ok(chain)
}

/// The reset-1 event and report roles as a later consumer supplies them.
fn reset_producer() -> [(&'static str, String); 2] {
    let (event, report) = reset_paths(1);
    [
        ("last_reset_event", event),
        ("parameter_state_report", report),
    ]
}

/// Asserts backward 2 exited with a usage error naming `message` and published no gradients.
fn assert_backward_refused(
    chain: &TrainingChain,
    output: &Output,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    let produced = chain.report(BACKWARD_2_REPORT)?;
    assert_eq!(output.status.code(), Some(2), "{produced}");
    assert!(produced.contains(message), "{produced}");
    let snapshot = "outputs/backward-2-gradient_snapshot.bin";
    assert!(!chain.directory.exists(snapshot));
    Ok(())
}

/// Runs backward 2 on the reset state, adopting the reset with its event.
fn adopt_reset(chain: &TrainingChain) -> Result<String, Box<dyn Error>> {
    let output = chain.backward_with(2, &StatePaths::reset(1).parameters, &reset_producer())?;
    let produced = chain.report(BACKWARD_2_REPORT)?;
    if output.status.code() != Some(0) {
        return Err(produced.into());
    }
    Ok(produced)
}

#[test]
fn should_continue_one_lineage_through_a_reset_when_backward_and_apply_consume_it()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: one update and one reset after it.
        let chain = reset_after_update(variant)?;
        let reset = StatePaths::reset(1);
        let post = generation(&chain, &reset)?;
        let event = ("last_reset_event", reset_paths(1).0);

        // When: backward adopts the reset with its event and apply 2 consumes its gradients with
        // the event; then backward adopts apply 2 and apply 3 consumes its gradients with the event.
        let produced = adopt_reset(&chain)?;
        let second = chain.apply_with(2, &reset, &[], std::slice::from_ref(&event))?;
        let applied = chain.report(APPLY_2_REPORT)?;
        assert_eq!(second.status.code(), Some(0), "{variant}: {applied}");
        let after = StatePaths::after(2);
        let backward = chain.backward(3, &after.parameters, Some(APPLY_2_REPORT))?;
        assert_eq!(backward.status.code(), Some(0), "{variant}");
        let third = chain.apply_with(3, &after, &[], &[event])?;
        let report = chain.report("outputs/apply-3-report.json")?;
        assert_eq!(third.status.code(), Some(0), "{variant}: {report}");

        // Then: the gradients carry the post-reset generation; apply 2's evidence starts from it
        // and from the update count the reset left unchanged; the ledger stays the reset's.
        let adopted = string_member(&produced, "parameter_generation_id");
        assert_eq!(adopted.as_deref(), Some(post.as_str()), "{variant}");
        let minted = generation(&chain, &after)?;
        let evidence = chain.update_evidence(2, &reset, [&post, &minted], [1, 2])?;
        assert!(applied.contains(&evidence), "{variant}: {applied}");
        let ledger = chain.read(&reset.neuron_reset_ledger)?;
        assert_eq!(
            chain.read(&StatePaths::after(3).neuron_reset_ledger)?,
            ledger
        );
    }
    Ok(())
}

#[test]
fn should_refuse_apply_without_the_last_reset_event_when_the_ledger_has_entries()
-> Result<(), Box<dyn Error>> {
    // Given: one reset after an update, and backward gradients adopting it.
    let chain = reset_after_update("adamw32")?;
    adopt_reset(&chain)?;

    // When: apply 2 consumes the reset state without its event.
    let output = chain.apply(2, &StatePaths::reset(1), &[])?;

    // Then: the ledger's entries require the event, so nothing is published.
    assert_refused(
        &chain,
        2,
        &output,
        2,
        "a ledger with entries requires its last_reset_event",
    )
}

#[test]
fn should_refuse_a_last_reset_event_of_another_state_when_apply_binds_it()
-> Result<(), Box<dyn Error>> {
    // Given: one reset after an update, backward gradients adopting it, and the event of another
    // reset whose post-reset ledger is not this state's.
    let chain = reset_after_update("adamw32")?;
    adopt_reset(&chain)?;
    let other = chain.reset(2, &StatePaths::initial(), &[(0, 0)], &[])?;
    assert_eq!(other.status.code(), Some(0));
    let event = ("last_reset_event", reset_paths(2).0);

    // When: apply 2 consumes the reset state with the other event.
    let output = chain.apply_with(2, &StatePaths::reset(1), &[], &[event])?;

    // Then: the event does not describe this state.
    assert_refused(&chain, 2, &output, 2, "last reset event lineage")
}

#[test]
fn should_refuse_backward_adoption_of_a_reset_report_without_its_event()
-> Result<(), Box<dyn Error>> {
    // Given: one reset after an update.
    let chain = reset_after_update("adamw32")?;
    let [_, report] = reset_producer();

    // When: backward adopts the reset report without its event.
    let output = chain.backward_with(2, &StatePaths::reset(1).parameters, &[report])?;

    // Then: the reset producer's report needs its event; no gradients are published.
    assert_backward_refused(
        &chain,
        &output,
        "a reset-neurons parameter state report requires last_reset_event",
    )
}

#[test]
fn should_refuse_backward_adoption_of_a_reset_report_for_other_parameters()
-> Result<(), Box<dyn Error>> {
    // Given: one reset after an update.
    let chain = reset_after_update("adamw32")?;

    // When: backward adopts the reset with its event on the update's parameters.
    let output = chain.backward_with(2, &StatePaths::after(1).parameters, &reset_producer())?;

    // Then: those parameters are not the reset producer's next parameters.
    assert_backward_refused(
        &chain,
        &output,
        "parameters differ from the producer's next_parameters",
    )
}

#[test]
fn should_refuse_backward_adoption_when_the_event_ledger_is_not_the_report_ledger()
-> Result<(), Box<dyn Error>> {
    // Given: one reset after an update and a copy of its report naming another next ledger.
    let chain = reset_after_update("adamw32")?;
    let (event, report) = reset_paths(1);
    let ledger = sha256_hex(&chain.read(&StatePaths::reset(1).neuron_reset_ledger)?);
    let original = chain.report(&report)?;
    assert!(original.contains(&ledger), "{original}");
    let forged = original.replace(&ledger, &"a".repeat(64));
    chain
        .directory
        .write("forged-reset-report.json", forged.as_bytes())?;
    let roles = [
        ("last_reset_event", event),
        (
            "parameter_state_report",
            "forged-reset-report.json".to_owned(),
        ),
    ];

    // When: backward adopts the forged report with the genuine event.
    let output = chain.backward_with(2, &StatePaths::reset(1).parameters, &roles)?;

    // Then: the event's post-reset ledger is not the report's next ledger.
    assert_backward_refused(
        &chain,
        &output,
        "the event's post-reset ledger is not the producer's next ledger",
    )
}
