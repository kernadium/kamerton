//! Black-box reset lineage: a reset of a reset continues through the producer report and the
//! previous event supplied as `last_reset_event`; a missing, foreign, superfluous or superseded
//! event is refused, and a train-step producer continues into reset.

use std::error::Error;

use super::neuron_reset_cases::{assert_reset_refused, generation};
use super::optimizer_update_cases::optimizer;
use super::process_fixture::{input_reference, string_member};
use super::reset_chain::reset_paths;
use super::training_chain::{StatePaths, TrainingChain};

/// A lineage whose initial state reset 1 has reset on cohort (0, 1).
fn reset_chain() -> Result<TrainingChain, Box<dyn Error>> {
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let output = chain.reset(1, &StatePaths::initial(), &[(0, 1)], &[])?;
    if output.status.code() != Some(0) {
        return Err(chain.report(&reset_paths(1).1)?.into());
    }
    Ok(chain)
}

/// The report and event roles of reset `step` as a later consumer supplies them.
fn reset_roles(step: usize) -> [(&'static str, String); 2] {
    let (event, report) = reset_paths(step);
    [
        ("last_reset_event", event),
        ("parameter_state_report", report),
    ]
}

#[test]
fn should_continue_from_the_previous_event_when_a_reset_follows_a_reset()
-> Result<(), Box<dyn Error>> {
    // Given: one completed reset of cohort (0, 1).
    let chain = reset_chain()?;
    let first = chain.report(&reset_paths(1).0)?;

    // When: its next state is reset again on the same cohort with its report and event.
    let output = chain.reset(2, &StatePaths::reset(1), &[(0, 1)], &reset_roles(1))?;

    // Then: the second event continues the first: its pre-reset generation and ledger are the
    // first's post-reset ones, and the ledger records the cohort's second generation.
    let report = chain.report(&reset_paths(2).1)?;
    assert_eq!(output.status.code(), Some(0), "{report}");
    let second = chain.report(&reset_paths(2).0)?;
    let pairs = [
        (
            "pre_parameter_generation_id",
            "post_parameter_generation_id",
        ),
        (
            "pre_neuron_reset_generation_ledger_sha256",
            "post_neuron_reset_generation_ledger_sha256",
        ),
    ];
    for (pre, post) in pairs {
        assert_eq!(
            string_member(&second, pre),
            string_member(&first, post),
            "{pre}"
        );
    }
    assert!(second.contains("\"neuron_reset_generation\":2"), "{second}");
    assert_eq!(
        string_member(&second, "post_parameter_generation_id"),
        Some(generation(&chain, &StatePaths::reset(2))?)
    );
    Ok(())
}

#[test]
fn should_refuse_a_reset_producer_report_without_its_event() -> Result<(), Box<dyn Error>> {
    // Given: one completed reset.
    let chain = reset_chain()?;
    let [_, report] = reset_roles(1);

    // When: its next state is reset with the report but without the event.
    let output = chain.reset(2, &StatePaths::reset(1), &[(0, 1)], &[report])?;

    // Then: the reset producer's report needs its event.
    assert_reset_refused(
        &chain,
        2,
        &output,
        2,
        "a reset-neurons parameter state report requires last_reset_event",
    )
}

#[test]
fn should_refuse_an_event_that_is_not_the_producer_event() -> Result<(), Box<dyn Error>> {
    // Given: one completed reset and a second event from another reset of the initial state.
    let chain = reset_chain()?;
    let other = chain.reset(3, &StatePaths::initial(), &[(1, 1)], &[])?;
    assert_eq!(other.status.code(), Some(0));
    let [_, report] = reset_roles(1);

    // When: the first reset's next state is reset with its report and the other event.
    let event = ("last_reset_event", reset_paths(3).0);
    let output = chain.reset(2, &StatePaths::reset(1), &[(0, 1)], &[event, report])?;

    // Then: the event is not the producer's neuron reset event.
    assert_reset_refused(
        &chain,
        2,
        &output,
        2,
        "last_reset_event is not the producer's neuron reset event",
    )
}

#[test]
fn should_refuse_a_last_reset_event_while_the_ledger_is_empty() -> Result<(), Box<dyn Error>> {
    // Given: one completed reset and its event.
    let chain = reset_chain()?;
    let [event, _] = reset_roles(1);

    // When: the initial state, whose ledger is empty, is reset with that event.
    let output = chain.reset(2, &StatePaths::initial(), &[(0, 1)], &[event])?;

    // Then: the event is refused as a usage error.
    assert_reset_refused(
        &chain,
        2,
        &output,
        2,
        "last_reset_event is supplied only while the ledger has entries",
    )
}

#[test]
fn should_refuse_a_foreign_prng_meaning_as_a_format_error() -> Result<(), Box<dyn Error>> {
    use kamerton_contracts::v1::{ProtocolJsonValue, canonicalize_protocol_json, parse_json};
    // Given: one completed reset and an authenticated event copy with a foreign consumed PRNG meaning.
    let chain = reset_chain()?;
    let (event, report) = reset_paths(1);
    let original = chain.read(&event)?;
    let mut document = parse_json(&original)?;
    let ProtocolJsonValue::Object(fields) = &mut document else {
        return Err("reset event is not an object".into());
    };
    let (_, ProtocolJsonValue::Object(versions)) = fields
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "spec_versions")
        .ok_or("reset spec meanings absent")?
    else {
        return Err("reset spec meanings are not an object".into());
    };
    let (_, meaning) = versions
        .iter_mut()
        .find(|(name, _)| name.as_ref() == "neuron_reset_prng")
        .ok_or("reset PRNG meaning absent")?;
    *meaning = ProtocolJsonValue::String("foreign_neuron_reset_prng_v1".into());
    let superseded = canonicalize_protocol_json(&document)?;
    assert!(
        superseded != original,
        "PRNG meaning mutation had no effect"
    );
    chain
        .directory
        .write("superseded-event.json", &superseded)?;
    let producer_report = chain.report(&report)?;
    let original_reference = input_reference("neuron_reset_event", &event, &original);
    assert_eq!(
        producer_report.matches(&original_reference).count(),
        1,
        "producer must bind exactly one reset event"
    );
    // Preserve role, representation and producer path; rebind both content length and SHA.
    let relabelled = producer_report.replacen(
        &original_reference,
        &input_reference("neuron_reset_event", &event, &superseded),
        1,
    );
    assert!(
        relabelled != producer_report,
        "event report rebinding had no effect"
    );
    chain
        .directory
        .write("superseded-report.json", relabelled.as_bytes())?;
    let roles = [
        ("last_reset_event", "superseded-event.json".to_owned()),
        (
            "parameter_state_report",
            "superseded-report.json".to_owned(),
        ),
    ];

    // When: the next state is reset with both copies.
    let output = chain.reset(2, &StatePaths::reset(1), &[(0, 1)], &roles)?;

    // Then: its foreign consumed meaning is refused by the event reader as persisted-format exit 4.
    assert_reset_refused(&chain, 2, &output, 4, "last reset event")
}

#[test]
fn should_continue_a_train_step_state_into_reset() -> Result<(), Box<dyn Error>> {
    // Given: one train-step from the initial state and its producer report.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let step = chain.train_step(1, &StatePaths::initial(), &[], &[])?;
    assert_eq!(step.status.code(), Some(0));
    let report = (
        "parameter_state_report",
        "outputs/train-1-report.json".to_owned(),
    );

    // When: its next state is reset with that report.
    let output = chain.reset(1, &StatePaths::trained(1), &[(0, 1)], &[report])?;

    // Then: the reset adopts that trained generation and publishes a distinct successor.
    let report = chain.report(&reset_paths(1).1)?;
    assert_eq!(output.status.code(), Some(0), "{report}");
    let event = chain.report(&reset_paths(1).0)?;
    let incoming = generation(&chain, &StatePaths::trained(1))?;
    let outgoing = generation(&chain, &StatePaths::reset(1))?;
    assert_eq!(
        string_member(&event, "pre_parameter_generation_id"),
        Some(incoming.clone())
    );
    assert_eq!(
        string_member(&event, "post_parameter_generation_id"),
        Some(outgoing.clone())
    );
    assert_ne!(incoming, outgoing);
    Ok(())
}
