//! Current-format producer authority across ordinary routes, including saved reset history.

use std::{error::Error, process::Output};

use super::optimizer_update_cases::{VARIANTS, optimizer};
use super::process_fixture::{BFLOAT16_REQUESTED_EXECUTION, REQUESTED_EXECUTION, string_member};
use super::reset_chain::reset_paths;
use super::training_chain::{COHORT_COUNT, StatePaths, TrainingChain};

fn success(chain: &TrainingChain, output: &Output, report: &str) -> Result<String, Box<dyn Error>> {
    let text = chain.report(report)?;
    assert_eq!(output.status.code(), Some(0), "{text}");
    assert!(
        output.stdout.is_empty() && output.stderr.is_empty(),
        "report={report}; stdout={:?}; stderr={:?}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(text)
}

fn producer(path: &str) -> [(&'static str, String); 1] {
    [("parameter_state_report", path.to_owned())]
}

#[test]
fn should_continue_frozen_and_reset_lineage_across_every_ordinary_state_producer()
-> Result<(), Box<dyn Error>> {
    for execution in [REQUESTED_EXECUTION, BFLOAT16_REQUESTED_EXECUTION] {
        for variant in VARIANTS {
            // Given: an initial state and a train-step freezing every parameter update cohort.
            let chain = TrainingChain::initialized_in(&optimizer(variant), execution)?;
            let initial = StatePaths::initial();
            let frozen = (0..COHORT_COUNT).collect::<Vec<_>>();
            let first = chain.train_step(1, &initial, &frozen, &[])?;
            success(&chain, &first, "outputs/train-1-report.json")?;
            let trained = StatePaths::trained(1);
            assert_eq!(
                chain.read(&initial.parameters)?,
                chain.read(&trained.parameters)?
            );
            let authority = producer("outputs/train-1-report.json");

            // When: graph consumers adopt it, train continues it, reset changes it, and subsequent
            // train-step/train/reset consumers retain the reset event without replaying reset.
            let graph = chain.backward_with(2, &trained.parameters, &authority)?;
            let snapshot = success(&chain, &graph, "outputs/backward-2-report.json")?;
            assert_ne!(
                string_member(&snapshot, "parameter_generation_id"),
                string_member(&snapshot, "parameter_fingerprint_sha256")
            );
            let forward = chain.forward_with(1, &trained.parameters, false, &authority)?;
            success(&chain, &forward, "outputs/forward-1-report.json")?;
            let sequence = chain.train(2, &trained, (2, &[]), &authority)?;
            success(&chain, &sequence, "outputs/sequence-2-report.json")?;
            let reset = chain.reset(
                1,
                &StatePaths::sequence(2),
                &[(1, 2)],
                &producer("outputs/sequence-2-report.json"),
            )?;
            success(&chain, &reset, &reset_paths(1).1)?;
            let reset_authority = [
                ("last_reset_event", reset_paths(1).0),
                ("parameter_state_report", reset_paths(1).1),
            ];
            let reset_forward =
                chain.forward_with(2, &StatePaths::reset(1).parameters, false, &reset_authority)?;
            success(&chain, &reset_forward, "outputs/forward-2-report.json")?;
            let next = chain.train_step(3, &StatePaths::reset(1), &[], &reset_authority)?;
            success(&chain, &next, "outputs/train-3-report.json")?;
            let history = [
                ("last_reset_event", reset_paths(1).0),
                (
                    "parameter_state_report",
                    "outputs/train-3-report.json".to_owned(),
                ),
            ];
            let last = chain.train(4, &StatePaths::trained(3), (2, &[]), &history)?;
            let report = success(&chain, &last, "outputs/sequence-4-report.json")?;
            let final_history = [
                ("last_reset_event", reset_paths(1).0),
                (
                    "parameter_state_report",
                    "outputs/sequence-4-report.json".to_owned(),
                ),
            ];
            let final_reset =
                chain.reset(2, &StatePaths::sequence(4), &[(0, 0)], &final_history)?;
            success(&chain, &final_reset, &reset_paths(2).1)?;

            // Then: six updates have occurred, and ordinary updates preserved the reset ledger.
            assert!(report.contains("\"update_count\":\"6\""), "{report}");
            assert_eq!(
                chain.read(&StatePaths::reset(1).neuron_reset_ledger)?,
                chain.read(&StatePaths::sequence(4).neuron_reset_ledger)?
            );
        }
    }
    Ok(())
}

#[test]
fn should_refuse_forged_train_chain_evidence_before_adopting_next_state()
-> Result<(), Box<dyn Error>> {
    // Given: a real two-update producer and copies breaking one train-step evidence binding.
    let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
    let output = chain.train(1, &StatePaths::initial(), (2, &[]), &[])?;
    let report = success(&chain, &output, "outputs/sequence-1-report.json")?;
    let mutations = [
        (
            "\"step_ordinal\":\"00000001\"",
            "\"step_ordinal\":\"00000002\"",
            2,
        ),
        (
            "\"incoming_parameter_generation_id\":\"",
            "\"incoming_parameter_generation_id\":\"0",
            4,
        ),
        (
            "\"outgoing_parameter_generation_id\":\"",
            "\"outgoing_parameter_generation_id\":\"0",
            4,
        ),
        ("\"update_count\":\"2\"", "\"update_count\":\"3\"", 2),
    ];
    for (label, (from, to, code)) in (2..).zip(mutations) {
        let altered = report.replacen(from, to, 1);
        assert_ne!(altered, report);
        chain
            .directory
            .write("altered-report.json", altered.as_bytes())?;

        // When: a state consumer authenticates the altered report's actual bytes.
        let output = chain.train_step(
            label,
            &StatePaths::sequence(1),
            &[],
            &producer("altered-report.json"),
        )?;

        // Then: malformed chain authority is exit 4 and contradictions are exit 2, with no next-state publication.
        let failure = chain.report(&format!("outputs/train-{label}-report.json"))?;
        assert_eq!(output.status.code(), Some(code), "{failure}");
        assert!(
            !chain
                .directory
                .exists(&StatePaths::trained(label).parameters)
        );
    }
    Ok(())
}

#[test]
fn should_withhold_source_provenance_until_complete_state_and_selection_admission()
-> Result<(), Box<dyn Error>> {
    for malformed in [false, true] {
        // Given: an authenticated descriptor, either complete or a malformed lookalike with a digest.
        let chain = TrainingChain::initialized(&optimizer("adamw32"))?;
        let initial = StatePaths::initial();
        let descriptor = String::from_utf8(chain.read(&initial.optimizer_state)?)?;
        let digest =
            string_member(&descriptor, "configuration_sha256").ok_or("source configuration")?;
        if malformed {
            chain.directory.write(
                &initial.optimizer_state,
                format!("{{\"configuration_sha256\":\"{digest}\"}}").as_bytes(),
            )?;
        }

        // When: train-step refuses malformed state or an invalid frozen cohort.
        let frozen = if malformed {
            vec![]
        } else {
            vec![COHORT_COUNT]
        };
        let output = chain.train_step(1, &initial, &frozen, &[])?;

        // Then: the failure has closed empty transaction provenance and preserves only lawful source authority.
        let report = chain.report("outputs/train-1-report.json")?;
        assert_eq!(
            output.status.code(),
            Some(if malformed { 4 } else { 2 }),
            "{report}"
        );
        assert!(
            report.contains("\"source_state_configuration_sha256\":null"),
            "{report}"
        );
        assert!(report.contains("\"snapshots\":[]"));
        assert!(report.contains("\"train_steps\":[]"));
        assert!(report.contains("\"update_evidence\":null"));
        assert!(!chain.directory.exists(&StatePaths::trained(1).parameters));
    }
    Ok(())
}
