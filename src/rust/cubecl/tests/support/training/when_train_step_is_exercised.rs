//! Black-box HIP `train-step`: one fresh-process update from the initial training
//! state that publishes what backward and apply-optimizer publish for the same transaction, and
//! its refusals.

use std::error::Error;
use std::process::Output;

use super::optimizer_update_cases::{VARIANTS, optimizer};
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, string_member};
use super::training_chain::{StatePaths, TrainingChain, initialized_one_step_chain};

/// The three incoming-generation outputs train-step `step` publishes beside its next state.
fn graph_outputs(step: usize) -> [String; 3] {
    ["output", "backward_output", "gradient_snapshot"]
        .map(|role| format!("outputs/train-{step}-{role}.bin"))
}

/// Asserts train-step `step` exited with `code`, reported `message` and published no output.
fn assert_train_refused(
    chain: &TrainingChain,
    step: usize,
    output: &Output,
    code: i32,
    message: &str,
) -> Result<(), Box<dyn Error>> {
    let report = chain.report(&format!("outputs/train-{step}-report.json"))?;
    assert_eq!(output.status.code(), Some(code), "{report}");
    assert!(report.contains(message), "{report}");
    let trained = StatePaths::trained(step);
    for path in graph_outputs(step).iter().chain([
        &trained.parameters,
        &trained.optimizer_state,
        &trained.optimizer_state_tensorpack,
        &trained.neuron_reset_ledger,
    ]) {
        assert!(!chain.directory.exists(path), "{path}");
    }
    Ok(())
}

#[test]
fn should_publish_seven_outputs_of_the_incoming_generation_when_train_step_starts_initially()
-> Result<(), Box<dyn Error>> {
    for variant in VARIANTS {
        // Given: an initialized lineage and its initial generation.
        let chain = TrainingChain::initialized(&optimizer(variant))?;
        let record = chain.report("outputs/initialization_record.bin")?;
        let initial = string_member(&record, "parameter_generation_id").ok_or("record")?;

        // When: one fresh process runs train-step from the initial state.
        let output = chain.train_step(1, &StatePaths::initial(), &[], &[])?;

        // Then: the gradient snapshot names train-step at the incoming generation, and the
        // update evidence binds the initial state (count 0) to the published next state (count 1).
        let report = chain.report("outputs/train-1-report.json")?;
        assert_eq!(output.status.code(), Some(0), "{variant}: {report}");
        assert!(output.stdout.is_empty() && output.stderr.is_empty());
        assert!(report.contains("\"producer_verb\":\"train-step\""));
        assert_eq!(
            string_member(&report, "parameter_generation_id"),
            Some(initial.clone())
        );
        let trained = StatePaths::trained(1);
        let descriptor = String::from_utf8(chain.read(&trained.optimizer_state)?)?;
        let minted = string_member(&descriptor, "parameter_generation_id").ok_or("minted")?;
        let states = [&StatePaths::initial(), &trained];
        let evidence = chain.update_evidence_between(1, states, [&initial, &minted], [0, 1])?;
        assert!(report.contains(&evidence), "{variant}: {report}");
        let source = String::from_utf8(chain.read(&StatePaths::initial().optimizer_state)?)?;
        let source = string_member(&source, "configuration_sha256").ok_or("source")?;
        assert!(report.contains(&format!(
            "\"source_state_configuration_sha256\":\"{source}\""
        )));
        assert!(report.contains("\"train_steps\":[]"));
        for path in graph_outputs(1) {
            assert!(chain.directory.exists(&path), "{path}");
        }
    }
    Ok(())
}

#[test]
fn should_publish_the_bytes_of_backward_then_apply_optimizer_when_both_compose_one_update()
-> Result<(), Box<dyn Error>> {
    for execution in [BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION] {
        // Given: one lineage and the same batch and frozen cohort for both compositions.
        let chain = TrainingChain::initialized_in(&optimizer("adamw32"), execution)?;
        let initial = StatePaths::initial();

        // When: train-step runs, and backward then apply-optimizer run the same update.
        let trained = chain.train_step(1, &initial, &[5], &[])?;
        let backward = chain.backward(1, &initial.parameters, None)?;
        let applied = chain.apply(1, &initial, &[5])?;

        // Then: both mint one generation and publish identical gradients and next state.
        assert_eq!(
            [trained, backward, applied].map(|output| output.status.code()),
            [Some(0); 3],
            "{}",
            chain.report("outputs/train-1-report.json")?
        );
        let [next, after] = [StatePaths::trained(1), StatePaths::after(1)];
        for (left, right) in [
            (&next.parameters, &after.parameters),
            (&next.optimizer_state, &after.optimizer_state),
            (
                &next.optimizer_state_tensorpack,
                &after.optimizer_state_tensorpack,
            ),
            (&next.neuron_reset_ledger, &after.neuron_reset_ledger),
        ] {
            assert_eq!(chain.read(left)?, chain.read(right)?, "{left}");
        }
        let [_, backward_output, snapshot] = graph_outputs(1);
        assert_eq!(
            chain.read(&backward_output)?,
            chain.read("outputs/backward-1-output.bin")?
        );
        assert_eq!(
            chain.read(&snapshot)?,
            chain.read("outputs/backward-1-gradient_snapshot.bin")?
        );
    }
    Ok(())
}

#[test]
fn should_publish_identical_bytes_when_fresh_processes_run_the_same_train_step()
-> Result<(), Box<dyn Error>> {
    // Given: two independent lineages initialized identically.
    let chains = [
        TrainingChain::initialized(&optimizer("hybrid_blockwise_adamw8bit"))?,
        TrainingChain::initialized(&optimizer("hybrid_blockwise_adamw8bit"))?,
    ];

    // When: each runs the same train-step in its own fresh process.
    for chain in &chains {
        let output = chain.train_step(1, &StatePaths::initial(), &[], &[])?;
        assert_eq!(output.status.code(), Some(0));
    }

    // Then: every output and the report are byte-identical.
    let trained = StatePaths::trained(1);
    for path in graph_outputs(1).iter().chain([
        &trained.parameters,
        &trained.optimizer_state,
        &trained.optimizer_state_tensorpack,
        &trained.neuron_reset_ledger,
        &"outputs/train-1-report.json".to_owned(),
    ]) {
        assert_eq!(chains[0].read(path)?, chains[1].read(path)?, "{path}");
    }
    Ok(())
}

#[test]
fn should_refuse_a_later_state_without_its_producer_report() -> Result<(), Box<dyn Error>> {
    // Given: one train-step from the initial state.
    let chain = initialized_one_step_chain(&optimizer("adamw32"))?;

    // When: a second train-step consumes that trained state without a producer report.
    let output = chain.train_step(2, &StatePaths::trained(1), &[], &[])?;

    // Then: the later state is refused as a usage error and nothing is published.
    assert_train_refused(
        &chain,
        2,
        &output,
        2,
        "a later training state requires its parameter_state_report producer report",
    )
}

#[test]
fn should_refuse_held_diagnostics_or_invalid_optional_state_authority() -> Result<(), Box<dyn Error>>
{
    // Given: an initialized lineage and the three recognized optional roles.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let roles = [
        (
            "diagnostic_capture_selection",
            1,
            "the train-step diagnostic_capture_selection role is not served",
        ),
        (
            "last_reset_event",
            2,
            "last_reset_event requires parameter_state_report",
        ),
        (
            "parameter_state_report",
            2,
            "the consumed state is not the producer's next state",
        ),
    ];
    for (step, (role, code, message)) in (1..).zip(roles) {
        // When: train-step names the role beside its mandatory inputs.
        let extra = [(role, "outputs/init-report.json".to_owned())];
        let output = chain.train_step(step, &StatePaths::initial(), &[], &extra)?;

        // Then: held diagnostics or invalid state authority is refused without state publication.
        assert_train_refused(&chain, step, &output, code, message)?;
    }
    Ok(())
}

#[test]
fn should_refuse_a_relabelled_trained_state_when_train_step_has_no_producer_report()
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
    let descriptor = String::from_utf8(chain.read(&trained.optimizer_state)?)?;
    let minted = string_member(&descriptor, "parameter_generation_id").ok_or("descriptor")?;
    chain.directory.write(
        "forged_optimizer_state.bin",
        descriptor.replacen(&minted, &graph_only, 1).as_bytes(),
    )?;
    let state = StatePaths {
        optimizer_state: "forged_optimizer_state.bin".into(),
        ..trained
    };

    // When: train-step 2 runs from that relabelled trained state.
    let output = chain.train_step(2, &state, &[], &[])?;

    // Then: the graph-only generation is refused as authority for a trained state.
    assert_train_refused(
        &chain,
        2,
        &output,
        2,
        "a graph-only generation is authority only for the initial training state",
    )
}
