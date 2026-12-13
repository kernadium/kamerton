//! Black-box HIP `train`: a one-step train publishes train-step's final state, a
//! two-step train publishes the phase-separated chain's, each step is recorded once, and a later
//! state, the optional roles and a broken step sequence are refused.

use std::error::Error;
use std::process::Output;

use super::optimizer_update_cases::{VARIANTS, optimizer, side_generation};
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, string_member};
use super::train_sequence_chain::{reported_loss_bits, sequence_report};
use super::training_chain::{StatePaths, TrainingChain, initialized_one_step_chain, pack};

#[path = "when_train_is_exercised/session.rs"]
mod session;

/// Asserts that the four artifacts of `left` and `right` are byte-identical.
fn assert_same_state(
    chain: &TrainingChain,
    left: &StatePaths,
    right: &StatePaths,
) -> Result<(), Box<dyn Error>> {
    for (one, two) in [
        (&left.parameters, &right.parameters),
        (&left.optimizer_state, &right.optimizer_state),
        (
            &left.optimizer_state_tensorpack,
            &right.optimizer_state_tensorpack,
        ),
        (&left.neuron_reset_ledger, &right.neuron_reset_ledger),
    ] {
        assert_eq!(
            chain.read(one)?,
            chain.read(two)?,
            "{one} differs from {two}"
        );
    }
    Ok(())
}

/// Asserts train `label` exited with `code`, reported `message` and published no final state.
fn assert_train_refused(
    chain: &TrainingChain,
    label: usize,
    output: &Output,
    (code, message): (i32, &str),
) -> Result<(), Box<dyn Error>> {
    let report = chain.report(&sequence_report(label))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    assert!(report.contains("\"train_steps\":[]"), "{report}");
    assert!(
        !chain
            .directory
            .exists(&StatePaths::sequence(label).parameters)
    );
    Ok(())
}

#[test]
fn should_publish_the_train_step_final_state_when_one_step_trains() -> Result<(), Box<dyn Error>> {
    for (variant, execution) in [
        ("adamw32", REQUESTED_EXECUTION),
        ("hybrid_blockwise_adamw8bit", REQUESTED_EXECUTION),
        ("adamw32", BFLOAT16_REQUESTED_EXECUTION),
    ] {
        // Given: an initialized lineage, one train-step from its initial state with a frozen
        // cohort, and its update evidence.
        let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
        let initial = StatePaths::initial();
        let step = chain.train_step(1, &initial, &[5], &[])?;
        assert_eq!(step.status.code(), Some(0), "{variant}");
        let stepped = chain.report("outputs/train-1-report.json")?;

        // When: a one-step train runs from the same state, batch and freeze leaf.
        let output = chain.train(1, &initial, (1, &[5]), &[])?;

        // Then: the final state, the minted generation, the update evidence and the loss are
        // train-step's.
        let report = chain.report(&sequence_report(1))?;
        assert_eq!(output.status.code(), Some(0), "{variant}: {report}");
        assert_same_state(&chain, &StatePaths::sequence(1), &StatePaths::trained(1))?;
        let generations = [
            side_generation(&stepped, "before").ok_or("before")?,
            side_generation(&stepped, "after").ok_or("after")?,
        ];
        let evidence = chain.update_evidence_between(
            1,
            [&initial, &StatePaths::trained(1)],
            [&generations[0], &generations[1]],
            [0, 1],
        )?;
        assert!(stepped.contains(&evidence), "{variant}: {stepped}");
        assert!(report.contains(&evidence), "{variant}: {report}");
        let loss = chain.loss_bits("outputs/train-1-backward_output.bin")?;
        assert_eq!(reported_loss_bits(&report)?, [loss], "{variant}");
        assert_eq!(
            string_member(&report, "outgoing_parameter_generation_id").as_deref(),
            Some(generations[1].as_str()),
        );
    }
    Ok(())
}

#[test]
fn should_publish_the_phase_separated_chain_state_when_two_steps_train()
-> Result<(), Box<dyn Error>> {
    for (variant, execution) in VARIANTS.into_iter().flat_map(|variant| {
        [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION].map(|execution| (variant, execution))
    }) {
        // Given: backward and apply-optimizer twice from the initial state, the second backward
        // adopting the first update, each update freezing one cohort.
        let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
        let initial = StatePaths::initial();
        let mut state = StatePaths::initial();
        for step in 1..=2 {
            let report = (step > 1).then(|| format!("outputs/apply-{}-report.json", step - 1));
            let backward = chain.backward(step, &state.parameters, report.as_deref())?;
            assert_eq!(backward.status.code(), Some(0), "{variant} backward {step}");
            let apply = chain.apply(step, &state, &[5])?;
            assert_eq!(apply.status.code(), Some(0), "{variant} apply {step}");
            state = StatePaths::after(step);
        }

        // When: a two-step train runs from the initial state on the same batches and freeze.
        let output = chain.train(2, &initial, (2, &[5]), &[])?;

        // Then: its final state is apply 2's byte for byte; its records carry the chain's
        // generations and backward losses; its evidence spans both updates.
        let report = chain.report(&sequence_report(2))?;
        assert_eq!(output.status.code(), Some(0), "{variant}: {report}");
        assert_same_state(&chain, &StatePaths::sequence(2), &StatePaths::after(2))?;
        let generation = |path: &str| -> Result<String, Box<dyn Error>> {
            let descriptor = chain.report(path)?;
            Ok(string_member(&descriptor, "parameter_generation_id").ok_or("generation")?)
        };
        let [first, second] = [
            generation(&StatePaths::after(1).optimizer_state)?,
            generation(&StatePaths::after(2).optimizer_state)?,
        ];
        let record = generation(&initial.optimizer_state)?;
        for (ordinal, incoming, outgoing) in
            [("00000000", &record, &first), ("00000001", &first, &second)]
        {
            let fields = format!(
                r#""incoming_parameter_generation_id":"{incoming}","input_artifact_identity":{},"loss""#,
                chain.identity(&format!("step_{ordinal}_input"), "input.bin")?,
            );
            assert!(report.contains(&fields), "{variant} {ordinal}: {report}");
            let tail = format!(
                r#""outgoing_parameter_generation_id":"{outgoing}","step_ordinal":"{ordinal}","target_artifact_identity":{}"#,
                chain.identity(&format!("step_{ordinal}_target"), "target.bin")?,
            );
            assert!(report.contains(&tail), "{variant} {ordinal}: {report}");
        }
        let losses = [
            chain.loss_bits("outputs/backward-1-output.bin")?,
            chain.loss_bits("outputs/backward-2-output.bin")?,
        ];
        assert_eq!(reported_loss_bits(&report)?, losses, "{variant}");
        let evidence = chain.update_evidence_between(
            2,
            [&initial, &StatePaths::sequence(2)],
            [&record, &second],
            [0, 2],
        )?;
        assert!(report.contains(&evidence), "{variant}: {report}");
    }
    Ok(())
}

#[test]
fn should_refuse_a_later_state_without_its_producer_report() -> Result<(), Box<dyn Error>> {
    // Given: one train-step from the initial state.
    let chain = initialized_one_step_chain(&optimizer("adamw32"))?;

    // When: a train runs from its next state without a producer report.
    let output = chain.train(3, &StatePaths::trained(1), (1, &[]), &[])?;

    // Then: the later state is refused as a usage error.
    assert_train_refused(
        &chain,
        3,
        &output,
        (
            2,
            "a later training state requires its parameter_state_report producer report",
        ),
    )
}

#[test]
fn should_refuse_invalid_optional_state_authority_when_train_names_it() -> Result<(), Box<dyn Error>>
{
    // Given: an initialized lineage and each optional role naming some protocol artifact.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    for (label, role, message) in [
        (
            4,
            "last_reset_event",
            "last_reset_event requires parameter_state_report",
        ),
        (
            5,
            "parameter_state_report",
            "the consumed state is not the producer's next state",
        ),
    ] {
        // When: a train names the role.
        let extra = [(role, "outputs/init-report.json".to_owned())];
        let output = chain.train(label, &StatePaths::initial(), (1, &[]), &extra)?;

        // Then: the optional authority fails its required lineage join as a usage error.
        assert_train_refused(&chain, label, &output, (2, message))?;
    }
    Ok(())
}

#[test]
fn should_refuse_a_step_sequence_with_a_gap() -> Result<(), Box<dyn Error>> {
    // Given: an initialized lineage and a train whose second step is numbered 00000002.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let gap = [
        ("step_00000002_input", "input.bin".to_owned()),
        ("step_00000002_target", "target.bin".to_owned()),
    ];

    // When: the train runs.
    let output = chain.train(6, &StatePaths::initial(), (1, &[]), &gap)?;

    // Then: the sequence is refused as a usage error before any step.
    assert_train_refused(
        &chain,
        6,
        &output,
        (2, "train ordinals must be contiguous from zero"),
    )
}

#[test]
fn should_run_each_step_on_its_own_batch_when_steps_have_different_batches()
-> Result<(), Box<dyn Error>> {
    // Given: an initialized lineage and a second batch with another input.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    chain
        .directory
        .write("input-2.bin", &pack("input", &[-0.25, 1.5])?)?;
    let other = chain.read("input-2.bin")?;
    assert_ne!(other, chain.read("input.bin")?);

    // When: trains run the batches in the orders (first, second), (first, first) and
    // (second, first).
    let orders = [
        [("input.bin", "target.bin"), ("input-2.bin", "target.bin")],
        [("input.bin", "target.bin"), ("input.bin", "target.bin")],
        [("input-2.bin", "target.bin"), ("input.bin", "target.bin")],
    ];
    let mut states = Vec::new();
    for (index, order) in orders.iter().enumerate() {
        let label = 20 + index;
        let output = chain.train_batches(label, &StatePaths::initial(), (order, &[]), &[])?;
        let report = chain.report(&sequence_report(label))?;
        assert_eq!(output.status.code(), Some(0), "{report}");
        states.push(chain.read(&StatePaths::sequence(label).parameters)?);
    }

    // Then: each order ends in its own parameters.
    assert_ne!(states[0], states[1]);
    assert_ne!(states[0], states[2]);
    assert_ne!(states[1], states[2]);
    Ok(())
}

#[test]
fn should_refuse_a_relabelled_trained_state_when_train_has_no_producer_report()
-> Result<(), Box<dyn Error>> {
    // Given: one train-step, graph-only gradients of its next parameters, and its next
    // descriptor relabelled with their graph-only generation (the parameters' fingerprint).
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let first = chain.train_step(1, &StatePaths::initial(), &[], &[])?;
    assert_eq!(first.status.code(), Some(0));
    let trained = StatePaths::trained(1);
    let backward = chain.backward(2, &trained.parameters, None)?;
    assert_eq!(backward.status.code(), Some(0));
    let produced = chain.report("outputs/backward-2-report.json")?;
    let graph_only = string_member(&produced, "parameter_generation_id").ok_or("snapshot")?;
    let descriptor = chain.report(&trained.optimizer_state)?;
    let minted = string_member(&descriptor, "parameter_generation_id").ok_or("descriptor")?;
    chain.directory.write(
        "forged_optimizer_state.bin",
        descriptor.replacen(&minted, &graph_only, 1).as_bytes(),
    )?;
    let state = StatePaths {
        optimizer_state: "forged_optimizer_state.bin".into(),
        ..trained
    };

    // When: a train runs from that relabelled trained state.
    let output = chain.train(8, &state, (1, &[]), &[])?;

    // Then: the graph-only generation is refused as authority for a trained state.
    assert_train_refused(
        &chain,
        8,
        &output,
        (
            2,
            "a graph-only generation is authority only for the initial training state",
        ),
    )
}
