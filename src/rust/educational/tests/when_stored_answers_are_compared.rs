//! Six-scenario BF16 stored-answer comparisons for `rust_educational` routed through the ONE
//! canonical Python TOL-001 judge, covering all 15 graph phases, all 13 optimizer phases,
//! calibration-driven inventory closure, and planted wrong-answer negative controls.

#[path = "support/canonical_suite/native_execution.rs"]
mod native_execution;
#[path = "../../test_support/stored_answer_suite.rs"]
mod stored_answer_suite;

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use native_execution::{
    evaluate_scenario_graph, evaluate_scenario_optimizer, execute_native_graph_phase,
    execute_native_optimizer_phase, verified_graph_baseline, verified_optimizer_baseline,
};
use rstest::rstest;
use stored_answer_suite::{
    GoldenCaseManifest, JudgmentEnforcement, TargetedRole, assert_calibrated_slice,
    compare_graph_phase, evaluate_graph_payloads, evaluate_optimizer_payloads,
    find_non_square_control_gap_role, load_expected_inventory, mutate_tensorpack_bf16_codes,
    mutate_tensorpack_fp32_first, replace_optimizer_state_tensorpack, retype_tensorpack_record,
    slice_calibration_phase, slice_calibration_rows, transpose_tensorpack_record,
    verify_calibration_closure,
};

struct GraphScenarioSpec {
    roster_id: &'static str,
    phases: &'static [&'static str],
}

#[test]
fn should_refuse_a_control_mutation_without_one_unambiguous_descriptor_binding() {
    // Given: an optimizer mutation must replace exactly one authenticated digest.
    let state = vec![1, 2];
    let digest = kamerton_cryptography::sha256_hex(&state);
    for (descriptor, replacement, reason) in [
        (
            digest.clone(),
            vec![3],
            "in-place optimizer state mutation must preserve byte count",
        ),
        (
            digest.clone(),
            state.clone(),
            "optimizer state mutation left digest unchanged",
        ),
        (
            String::new(),
            vec![2, 1],
            "expected exactly one optimizer state digest occurrence, found 0",
        ),
        (
            digest.repeat(2),
            vec![2, 1],
            "expected exactly one optimizer state digest occurrence, found 2",
        ),
    ] {
        let members = [vec![], descriptor.into_bytes(), state.clone(), vec![]];
        // When: try to construct the planted negative control.
        let result = replace_optimizer_state_tensorpack(&members, replacement);
        // Then: a malformed control is never accepted as evidence against an engine.
        assert_eq!(result, Err(reason.to_owned()));
    }
}

#[test]
fn should_reject_missing_extra_and_repeated_judged_roles() {
    use std::collections::BTreeMap;
    use stored_answer_suite::{RoleDisposition, RoleOutcome, StoredRoleKey};
    // Given: one required calibrated role and its passing observation.
    let key = StoredRoleKey {
        case_id: "case".into(),
        roster_id: "1a".into(),
        numeric_mode: "bf16".into(),
        phase_id: "forward".into(),
        family: "graph".into(),
        role: "output".into(),
    };
    let expected = BTreeMap::from([(key.clone(), true)]);
    let unmet_screen = BTreeMap::from([(key.clone(), false)]);
    let observation = RoleOutcome {
        key,
        disposition: RoleDisposition::Passed,
    };
    // When: the judge omits, adds or duplicates a role, or reports a pass its screen did not support.
    let missing = verify_calibration_closure(&[], &expected);
    let extra = verify_calibration_closure(std::slice::from_ref(&observation), &BTreeMap::new());
    let unsupported_pass =
        verify_calibration_closure(std::slice::from_ref(&observation), &unmet_screen);
    let repeated = verify_calibration_closure(&[observation.clone(), observation], &expected);
    // Then: each distinct inventory fault is reported, not counted as a pass.
    for (result, reason) in [
        (missing, "missing calibrated roles"),
        (extra, "uncalibrated role judged"),
        (repeated, "duplicate judged role"),
        (unsupported_pass, "closure mismatch"),
    ] {
        assert!(result.is_err_and(|message| message.starts_with(reason)));
    }
}

struct OptimizerScenarioSpec {
    roster_id: &'static str,
    apply_numbers: &'static [u64],
}

const GRAPH_SCENARIOS: [GraphScenarioSpec; 6] = [
    GraphScenarioSpec {
        roster_id: "1a",
        phases: &["phase01"],
    },
    GraphScenarioSpec {
        roster_id: "1b",
        phases: &["phase01"],
    },
    GraphScenarioSpec {
        roster_id: "1-adv",
        phases: &["apply01"],
    },
    GraphScenarioSpec {
        roster_id: "2a",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
    GraphScenarioSpec {
        roster_id: "2b",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
    GraphScenarioSpec {
        roster_id: "3",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
];

const OPTIMIZER_SCENARIOS: [OptimizerScenarioSpec; 4] = [
    OptimizerScenarioSpec {
        roster_id: "1-adv",
        apply_numbers: &[1],
    },
    OptimizerScenarioSpec {
        roster_id: "2a",
        apply_numbers: &[1, 2, 3, 4],
    },
    OptimizerScenarioSpec {
        roster_id: "2b",
        apply_numbers: &[1, 2, 3, 4],
    },
    OptimizerScenarioSpec {
        roster_id: "3",
        apply_numbers: &[1, 2, 3, 4],
    },
];

fn graph_scenario(roster_id: &str) -> Result<&'static GraphScenarioSpec, String> {
    GRAPH_SCENARIOS
        .iter()
        .find(|scenario| scenario.roster_id == roster_id)
        .ok_or_else(|| format!("unknown graph scenario {roster_id}"))
}

fn optimizer_scenario(roster_id: &str) -> Result<&'static OptimizerScenarioSpec, String> {
    OPTIMIZER_SCENARIOS
        .iter()
        .find(|scenario| scenario.roster_id == roster_id)
        .ok_or_else(|| format!("unknown optimizer scenario {roster_id}"))
}

#[rstest]
#[case::scenario_1a("1a")]
#[case::scenario_1b("1b")]
#[case::scenario_1_adversarial("1-adv")]
#[case::scenario_2a("2a")]
#[case::scenario_2b("2b")]
#[case::scenario_3("3")]
fn should_pass_canonical_graph_comparisons_when_each_bf16_scenario_executes(
    #[case] roster_id: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the authenticated golden case manifest and canonical calibration slice.
    let scenario = graph_scenario(roster_id)?;
    let context = GoldenCaseManifest::open(scenario.roster_id, "bf16")?;
    let expected_slice = slice_calibration_rows(
        &load_expected_inventory()?,
        Some(roster_id),
        "bf16",
        &["graph"],
    );
    // When: rust_educational runs every graph forward and backward phase twice and submits to the ONE judge.
    let evaluation = evaluate_scenario_graph(&context, scenario.phases)?;
    // Then: observed roles close two-way against the canonical calibration slice with zero failures.
    assert_calibrated_slice("STORED_ANSWER_GRAPH", &evaluation, &expected_slice)?;
    Ok(())
}

#[rstest]
#[case::scenario_1_adversarial("1-adv")]
#[case::scenario_2a("2a")]
#[case::scenario_2b("2b")]
#[case::scenario_3("3")]
fn should_pass_canonical_optimizer_comparisons_when_each_bf16_scenario_executes(
    #[case] roster_id: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated starting states, gradients, freeze selections, and calibration slice.
    let scenario = optimizer_scenario(roster_id)?;
    let context = GoldenCaseManifest::open(scenario.roster_id, "bf16")?;
    let expected_slice = slice_calibration_rows(
        &load_expected_inventory()?,
        Some(roster_id),
        "bf16",
        &["masters", "moments", "cohort"],
    );
    // When: rust_educational applies every optimizer phase twice and submits to the ONE canonical judge.
    let evaluation = evaluate_scenario_optimizer(&context, scenario.apply_numbers)?;
    // Then: every judged optimizer role and exact update count closes against the calibration slice.
    assert!(
        evaluation.exact_failures.is_empty(),
        "optimizer exact failures in {roster_id}: {:?}",
        evaluation.exact_failures
    );
    assert_calibrated_slice("STORED_ANSWER_OPTIMIZER", &evaluation, &expected_slice)?;
    Ok(())
}

#[test]
fn should_match_complete_canonical_calibrated_inventory_when_all_six_scenarios_execute()
-> Result<(), Box<dyn Error>> {
    // Given: the complete calibrated inventory loaded directly from the ONE canonical Python reader.
    let expected_screen_by_key =
        slice_calibration_rows(&load_expected_inventory()?, None, "bf16", &[]);
    assert!(!expected_screen_by_key.is_empty());
    let expected_passed = expected_screen_by_key
        .values()
        .filter(|&&control_screen_met| control_screen_met)
        .count();
    let expected_no_evidence = expected_screen_by_key.len() - expected_passed;
    // When: all 15 BF16 graph phases and all 13 BF16 optimizer phases are judged canonically.
    let mut all_outcomes = Vec::new();
    for scenario in GRAPH_SCENARIOS {
        let context = GoldenCaseManifest::open(scenario.roster_id, "bf16")?;
        all_outcomes.extend(evaluate_scenario_graph(&context, scenario.phases)?.outcomes);
    }
    for scenario in OPTIMIZER_SCENARIOS {
        let context = GoldenCaseManifest::open(scenario.roster_id, "bf16")?;
        let evaluation = evaluate_scenario_optimizer(&context, scenario.apply_numbers)?;
        assert!(evaluation.exact_failures.is_empty());
        all_outcomes.extend(evaluation.outcomes);
    }
    // Then: two-way key equality and control-screen counts match the canonical calibration registry.
    let verified = verify_calibration_closure(&all_outcomes, &expected_screen_by_key)?;
    eprintln!(
        "STORED_ANSWER_TOTAL total={} passed={} no_evidence={}",
        expected_screen_by_key.len(),
        verified.passed,
        verified.no_evidence
    );
    assert_eq!(verified.passed, expected_passed);
    assert_eq!(verified.no_evidence, expected_no_evidence);
    Ok(())
}

fn assert_mutated_optimizer_rejection(
    context: &GoldenCaseManifest,
    apply_number: u64,
    members: &[Vec<u8>; 4],
    target: TargetedRole,
    expected_reason: &str,
) -> Result<Vec<String>, String> {
    let report = evaluate_optimizer_payloads(
        context,
        apply_number,
        members,
        JudgmentEnforcement::RecordAll,
    )?;
    assert!(report.role_failed_with(target.family, target.role, expected_reason));
    Ok(report.exact_failures)
}

#[test]
fn should_reject_planted_graph_numerical_and_exact_zero_faults_via_canonical_judge()
-> Result<(), Box<dyn Error>> {
    // Given: canonically judged passing unmutated BF16 graph observations for 1b and 1-adv.
    let context_1b = GoldenCaseManifest::open("1b", "bf16")?;
    let baseline_1b = verified_graph_baseline(&context_1b, "phase01", &["loss", "logits"])?;
    let context_adversarial = GoldenCaseManifest::open("1-adv", "bf16")?;
    let zero_role = "blocks.00000000.down_projection.weight";
    let baseline_adversarial =
        verified_graph_baseline(&context_adversarial, "apply01", &[zero_role])?;
    // When: normwise, nonfinite, exact-zero, and BF16 mismatch-count faults are planted.
    let normwise_backward =
        mutate_tensorpack_fp32_first(&baseline_1b.backward_tensorpack, "loss", 123.45_f32)?;
    let normwise_report = evaluate_graph_payloads(
        &context_1b,
        "phase01",
        &baseline_1b.forward_tensorpack,
        &normwise_backward,
        JudgmentEnforcement::RecordAll,
    )?;
    let nonfinite_backward =
        mutate_tensorpack_fp32_first(&baseline_1b.backward_tensorpack, "loss", f32::NAN)?;
    let nonfinite_report = evaluate_graph_payloads(
        &context_1b,
        "phase01",
        &baseline_1b.forward_tensorpack,
        &nonfinite_backward,
        JudgmentEnforcement::RecordAll,
    )?;
    let zero_backward = mutate_tensorpack_fp32_first(
        &baseline_adversarial.backward_tensorpack,
        zero_role,
        f32::from_bits(1),
    )?;
    let zero_report = evaluate_graph_payloads(
        &context_adversarial,
        "apply01",
        &baseline_adversarial.forward_tensorpack,
        &zero_backward,
        JudgmentEnforcement::RecordAll,
    )?;
    let many_indices: Vec<usize> = (0..64).collect();
    let bf16_count_forward =
        mutate_tensorpack_bf16_codes(&baseline_1b.forward_tensorpack, "logits", &many_indices, 1)?;
    let bf16_count_report = evaluate_graph_payloads(
        &context_1b,
        "phase01",
        &bf16_count_forward,
        &baseline_1b.backward_tensorpack,
        JudgmentEnforcement::RecordAll,
    )?;
    // Then: the ONE canonical judge rejects each specific planted role with its exact reason,
    // and phase-scoped calibration closure passes the baseline while refusing the planted loss fault.
    assert!(normwise_report.role_failed_with("graph", "loss", "normwise_limit"));
    assert!(nonfinite_report.role_failed_with("graph", "loss", "nonfinite_candidate"));
    assert!(zero_report.role_failed_with("graph", zero_role, "exact_zero"));
    assert!(bf16_count_report.role_failed_with("graph", "logits", "bf16_mismatch_count"));
    let phase_inventory = slice_calibration_phase(
        &load_expected_inventory()?,
        "1b",
        "bf16",
        "phase01",
        &["graph"],
    );
    let baseline_report = evaluate_graph_payloads(
        &context_1b,
        "phase01",
        &baseline_1b.forward_tensorpack,
        &baseline_1b.backward_tensorpack,
        JudgmentEnforcement::EnforcePassing,
    )?;
    verify_calibration_closure(&baseline_report.outcomes, &phase_inventory)?;
    let closure_error = verify_calibration_closure(&normwise_report.outcomes, &phase_inventory)
        .err()
        .ok_or("planted graph loss fault unexpectedly passed inventory closure")?;
    assert!(
        closure_error.contains("canonical TOL-001 failure") && closure_error.contains("loss"),
        "unexpected closure error: {closure_error}"
    );
    Ok(())
}

#[test]
fn should_refuse_reshaped_and_retyped_control_gap_roles_via_canonical_judge()
-> Result<(), Box<dyn Error>> {
    // Given: passing native BF16 graph stores for scenario 1a and one non-square control-gap role.
    let context_1a = GoldenCaseManifest::open("1a", "bf16")?;
    let baseline = execute_native_graph_phase(&context_1a, "phase01")?;
    let evaluation = evaluate_scenario_graph(&context_1a, &["phase01"])?;
    let control_gap_role =
        find_non_square_control_gap_role(&evaluation.outcomes, &baseline.backward_tensorpack)?;
    // When: that control-gap role is transposed in shape or retyped to Unsigned32.
    let transposed_backward =
        transpose_tensorpack_record(&baseline.backward_tensorpack, &control_gap_role)?;
    let retyped_backward = retype_tensorpack_record(
        &baseline.backward_tensorpack,
        &control_gap_role,
        ElementDataType::Unsigned32,
    )?;
    let transposed_result = compare_graph_phase(
        &context_1a.manifest_reference,
        "bf16",
        "phase01",
        &baseline.forward_tensorpack,
        &transposed_backward,
    );
    let retyped_result = compare_graph_phase(
        &context_1a.manifest_reference,
        "bf16",
        "phase01",
        &baseline.forward_tensorpack,
        &retyped_backward,
    );
    // Then: exact shape and dtype guards fire even on control-gap NoEvidence roles.
    assert!(transposed_result.is_err_and(|error| error.contains("exact dtype or shape differs")));
    assert!(retyped_result.is_err_and(|error| error.contains("observed storage dtype differs")));
    Ok(())
}

#[test]
fn should_reject_planted_optimizer_master_q8_zero_and_step_faults_via_canonical_judge()
-> Result<(), Box<dyn Error>> {
    // Given: canonically judged passing unmutated BF16 optimizer outputs for 1-adv, 3, and 2a.
    let master = TargetedRole::new("masters", "input_projection.weight");
    let zero_moment = TargetedRole::new(
        "moments",
        "blocks.00000000.down_projection.weight.first_moment",
    );
    let q8_moment = TargetedRole::new(
        "moments",
        "blocks.00000000.up_projection.weight.first_moment",
    );
    let cohort = TargetedRole::new("cohort", "optimizer_state.first_beta_product");
    let context_adversarial = GoldenCaseManifest::open("1-adv", "bf16")?;
    let baseline_adversarial =
        verified_optimizer_baseline(&context_adversarial, 1, &[master, zero_moment])?;
    let context_q8 = GoldenCaseManifest::open("3", "bf16")?;
    let baseline_q8 = verified_optimizer_baseline(&context_q8, 1, &[q8_moment])?;
    let context_2a = GoldenCaseManifest::open("2a", "bf16")?;
    let _baseline_2a = verified_optimizer_baseline(&context_2a, 1, &[cohort])?;
    let apply02_2a = execute_native_optimizer_phase(&context_2a, 2)?;
    // When: master weight, Q8 moment scale, frozen zero moment, and update-step faults are planted.
    let mut master_corrupted = baseline_adversarial.members.clone();
    master_corrupted[0] =
        mutate_tensorpack_fp32_first(&baseline_adversarial.members[0], master.role, 100.0_f32)?;
    let q8_state = mutate_tensorpack_fp32_first(
        &baseline_q8.members[2],
        "blocks.00000000.up_projection.weight.first_moment.moment_scale",
        50.0_f32,
    )?;
    let q8_corrupted = replace_optimizer_state_tensorpack(&baseline_q8.members, q8_state)?;
    let zero_state = mutate_tensorpack_fp32_first(
        &baseline_adversarial.members[2],
        zero_moment.role,
        f32::from_bits(1),
    )?;
    let zero_corrupted =
        replace_optimizer_state_tensorpack(&baseline_adversarial.members, zero_state)?;
    // Then: the ONE canonical judge rejects every specific planted optimizer role cleanly.
    assert_mutated_optimizer_rejection(
        &context_adversarial,
        1,
        &master_corrupted,
        master,
        "normwise_limit",
    )?;
    assert_mutated_optimizer_rejection(&context_q8, 1, &q8_corrupted, q8_moment, "normwise_limit")?;
    assert_mutated_optimizer_rejection(
        &context_adversarial,
        1,
        &zero_corrupted,
        zero_moment,
        "exact_zero",
    )?;
    let step_exact_failures = assert_mutated_optimizer_rejection(
        &context_2a,
        1,
        &apply02_2a.members,
        cohort,
        "exact_cohort_product",
    )?;
    assert_eq!(step_exact_failures, vec!["exact_update_count".to_owned()]);
    Ok(())
}
