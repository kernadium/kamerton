//! Black-box reset-neurons: one explicit reset over the authenticated current state, published as
//! four next-state artifacts and the produced event with the report last. A later state needs its
//! producer report, and a malformed selection is refused before any material is drawn.

use std::error::Error;
use std::process::Output;

use kamerton_cryptography::sha256_hex;

use super::optimizer_update_cases::{VARIANTS, applied_chain, optimizer};
use super::process_fixture::string_member;
use super::reset_chain::{reset_paths, selection_leaf};
use super::training_chain::{StatePaths, TrainingChain};

const APPLY_1_REPORT: &str = "outputs/apply-1-report.json";

/// Asserts reset `step` exited with `code`, reported `message` and published no next state.
pub(crate) fn assert_reset_refused(
    chain: &TrainingChain,
    step: usize,
    output: &Output,
    code: i32,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    let (event, report) = reset_paths(step);
    let report = chain.report(&report)?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    assert!(!chain.directory.exists(&StatePaths::reset(step).parameters));
    assert!(!chain.directory.exists(&event));
    Ok(())
}

/// Returns the descriptor generation of `state`.
pub(crate) fn generation(
    chain: &TrainingChain,
    state: &StatePaths,
) -> Result<String, Box<dyn Error>> {
    let descriptor = chain.report(&state.optimizer_state)?;
    Ok(string_member(&descriptor, "parameter_generation_id").ok_or("descriptor generation")?)
}

#[test]
fn should_publish_the_reset_state_and_its_event_when_reset_neurons_starts_initially()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: an initialized lineage and its initial state.
        let chain = TrainingChain::initialized(&optimizer(variant))?;
        let (initial, next) = (StatePaths::initial(), StatePaths::reset(1));

        // When: a fresh process resets two cohorts of the initial state.
        let output = chain.reset(1, &initial, &[(0, 1), (1, 2)], &[])?;

        // Then: the event names the request as its action, no policy, both generations and both
        // ledgers; the ledger records both cohorts once; the report carries no update evidence
        // and preserves the source configuration digest.
        let (event, report) = reset_paths(1);
        let report = chain.report(&report)?;
        assert_eq!(output.status.code(), Some(0), "{variant}: {report}");
        let event = chain.report(&event)?;
        let member = |name: &str| string_member(&event, name);
        let ledger = |state: &StatePaths| {
            Ok::<_, Box<dyn Error>>(sha256_hex(&chain.read(&state.neuron_reset_ledger)?))
        };
        assert_eq!(
            member("action_identity_sha256"),
            string_member(&report, "request_sha256")
        );
        assert!(event.contains("\"policy_identity_sha256\":null"), "{event}");
        assert_eq!(
            member("pre_parameter_generation_id"),
            Some(generation(&chain, &initial)?)
        );
        assert_eq!(
            member("post_parameter_generation_id"),
            Some(generation(&chain, &next)?)
        );
        assert_ne!(generation(&chain, &initial)?, generation(&chain, &next)?);
        assert_eq!(
            member("pre_neuron_reset_generation_ledger_sha256"),
            Some(ledger(&initial)?)
        );
        assert_eq!(
            member("post_neuron_reset_generation_ledger_sha256"),
            Some(ledger(&next)?)
        );
        assert!(chain.report(&next.neuron_reset_ledger)?.contains(
            r#""neuron_reset_generation_entries":[{"block_number":"0","intermediate_index":"1","neuron_reset_generation":1},{"block_number":"1","intermediate_index":"2","neuron_reset_generation":1}]"#
        ));
        assert!(report.contains("\"update_evidence\":null"), "{report}");
        let source = string_member(
            &chain.report(&initial.optimizer_state)?,
            "configuration_sha256",
        );
        assert_eq!(
            string_member(&report, "source_state_configuration_sha256"),
            source
        );
    }
    Ok(())
}

#[test]
fn should_mint_one_post_generation_when_the_same_reset_is_requested_twice()
-> Result<(), Box<dyn Error>> {
    // Given: an initialized lineage.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;

    // When: two requests with other output paths reset the same cohort of the initial state.
    let first = chain.reset(1, &StatePaths::initial(), &[(0, 1)], &[])?;
    let second = chain.reset(2, &StatePaths::initial(), &[(0, 1)], &[])?;

    // Then: both publish the same next state under one minted generation; only the events'
    // action identities, which name each request, differ.
    assert_eq!(
        (first.status.code(), second.status.code()),
        (Some(0), Some(0))
    );
    let (one, two) = (StatePaths::reset(1), StatePaths::reset(2));
    for (left, right) in [
        (&one.parameters, &two.parameters),
        (&one.optimizer_state, &two.optimizer_state),
        (
            &one.optimizer_state_tensorpack,
            &two.optimizer_state_tensorpack,
        ),
        (&one.neuron_reset_ledger, &two.neuron_reset_ledger),
    ] {
        assert_eq!(chain.read(left)?, chain.read(right)?, "{left}");
    }
    let events = [
        chain.report(&reset_paths(1).0)?,
        chain.report(&reset_paths(2).0)?,
    ];
    let action = |event: &str| string_member(event, "action_identity_sha256");
    assert_ne!(action(&events[0]), action(&events[1]));
    assert_eq!(
        events[0].replace(&action(&events[0]).ok_or("action")?, ""),
        events[1].replace(&action(&events[1]).ok_or("action")?, "")
    );
    Ok(())
}

#[test]
fn should_continue_the_lineage_when_reset_follows_an_optimizer_update() -> Result<(), Box<dyn Error>>
{
    for variant in VARIANTS {
        // Given: one applied update and its producer report.
        let chain = applied_chain(variant, &[])?;
        let applied = StatePaths::after(1);
        let report = ("parameter_state_report", APPLY_1_REPORT.to_owned());

        // When: a fresh process resets the updated state with that report.
        let output = chain.reset(1, &applied, &[(1, 0)], &[report])?;

        // Then: the reset continues from the update's generation.
        let produced = chain.report(&reset_paths(1).1)?;
        assert_eq!(output.status.code(), Some(0), "{variant}: {produced}");
        let event = chain.report(&reset_paths(1).0)?;
        let pre = string_member(&event, "pre_parameter_generation_id");
        assert_eq!(pre, Some(generation(&chain, &applied)?));
    }
    Ok(())
}

#[test]
fn should_refuse_a_later_state_without_its_producer_report() -> Result<(), Box<dyn Error>> {
    // Given: one applied update.
    let chain = applied_chain("adamw32", &[])?;

    // When: its next state is reset without the producer report.
    let output = chain.reset(1, &StatePaths::after(1), &[(0, 1)], &[])?;

    // Then: the later state is refused as a usage error before any reset.
    assert_reset_refused(
        &chain,
        1,
        &output,
        2,
        "a later training state requires its parameter_state_report producer report",
    )
}

#[test]
fn should_refuse_a_state_that_is_not_the_producer_next_state() -> Result<(), Box<dyn Error>> {
    // Given: one applied update and its producer report.
    let chain = applied_chain("adamw32", &[])?;
    let report = ("parameter_state_report", APPLY_1_REPORT.to_owned());

    // When: the initial state is reset with the update's report.
    let output = chain.reset(1, &StatePaths::initial(), &[(0, 1)], &[report])?;

    // Then: the report does not describe that state, so the reset is refused.
    assert_reset_refused(
        &chain,
        1,
        &output,
        2,
        "the consumed state is not the producer's next state",
    )
}

#[test]
fn should_refuse_a_malformed_or_out_of_range_selection() -> Result<(), Box<dyn Error>> {
    // Given: an initialized lineage (two blocks of three intermediate units) and leaves that
    // each break one selection rule.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let leaves = [
        (
            selection_leaf(&[(2, 0)]),
            "a selected coordinate is outside the model",
        ),
        (
            selection_leaf(&[(0, 3)]),
            "a selected coordinate is outside the model",
        ),
        (
            selection_leaf(&[(1, 0), (0, 1)]),
            "selected coordinates must be strictly ascending",
        ),
        (
            selection_leaf(&[(0, 1), (0, 1)]),
            "selected coordinates must be strictly ascending",
        ),
        (
            selection_leaf(&[]),
            "reset selection must carry a nonempty selected_coordinates",
        ),
        (
            selection_leaf(&[(0, 1)]).replace("\"1\"", "\"01\""),
            "a selected coordinate must be a canonical decimal string",
        ),
    ];

    for (step, (leaf, message)) in leaves.iter().enumerate() {
        // When: each leaf is requested for the initial state.
        let output = chain.reset_leaf(step + 1, &StatePaths::initial(), leaf, &[])?;

        // Then: each is refused as a usage error with its rule.
        assert_reset_refused(&chain, step + 1, &output, 2, message)?;
    }
    Ok(())
}

#[test]
fn should_refuse_a_relabelled_later_state_when_reset_has_no_producer_report()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update, graph-only gradients of its next parameters, and its next
    // descriptor relabelled with their graph-only generation (the parameters' fingerprint).
    let chain = applied_chain("adamw32", &[])?;
    let applied = StatePaths::after(1);
    let backward = chain.backward(2, &applied.parameters, None)?;
    assert_eq!(backward.status.code(), Some(0));
    let produced = chain.report("outputs/backward-2-report.json")?;
    let graph_only = string_member(&produced, "parameter_generation_id").ok_or("snapshot")?;
    let descriptor = chain.report(&applied.optimizer_state)?;
    let minted = generation(&chain, &applied)?;
    chain.directory.write(
        "forged_optimizer_state.bin",
        descriptor.replacen(&minted, &graph_only, 1).as_bytes(),
    )?;
    let state = StatePaths {
        optimizer_state: "forged_optimizer_state.bin".into(),
        ..applied
    };

    // When: the relabelled state is reset without a producer report.
    let output = chain.reset(1, &state, &[(0, 1)], &[])?;

    // Then: the graph-only generation is refused as authority for a later state.
    assert_reset_refused(
        &chain,
        1,
        &output,
        2,
        "a graph-only generation is authority only for the initial training state",
    )
}

#[test]
fn should_refuse_a_producer_report_whose_generation_is_not_the_descriptors()
-> Result<(), Box<dyn Error>> {
    // Given: one applied update and a copy of its report whose update evidence names another
    // after-generation.
    let chain = applied_chain("adamw32", &[])?;
    let minted = generation(&chain, &StatePaths::after(1))?;
    let report = chain.report(APPLY_1_REPORT)?;
    assert!(report.contains(&minted), "{report}");
    chain.directory.write(
        "forged-apply-1-report.json",
        report.replace(&minted, &"a".repeat(64)).as_bytes(),
    )?;
    let forged = (
        "parameter_state_report",
        "forged-apply-1-report.json".to_owned(),
    );

    // When: the update's next state is reset with the forged report.
    let output = chain.reset(1, &StatePaths::after(1), &[(0, 1)], &[forged])?;

    // Then: the report's generation is not the descriptor's, so the reset is refused.
    assert_reset_refused(
        &chain,
        1,
        &output,
        2,
        "the producer's generation is not the optimizer descriptor's",
    )
}
