//! Six-scenario BF16 stored-answer `TOL-001` comparison suite for `rust_optimized`, routed
//! through the ONE canonical Python judge (`kamerton_canonical`) with calibration-driven closure.

#[path = "support/stored_answers/runner.rs"]
mod runner;
#[path = "../../test_support/stored_answer_suite.rs"]
mod stored_answer_suite;

use std::error::Error;

use kamerton_contracts::v1::ElementDataType;
use rstest::rstest;
use runner::{
    capture_graph_phase, capture_optimizer_phase, capture_passing_graph_baseline,
    capture_passing_optimizer_baseline, run_graph_scenario, run_optimizer_scenario,
};
use stored_answer_suite::{
    GoldenCaseManifest, JudgmentEnforcement, TargetedRole, assert_calibrated_slice,
    compare_graph_phase, evaluate_graph_payloads, evaluate_optimizer_payloads,
    find_non_square_control_gap_role, load_expected_inventory, mutate_tensorpack_bf16_codes,
    mutate_tensorpack_fp32_first, replace_optimizer_state_tensorpack, retype_tensorpack_record,
    slice_calibration_phase, slice_calibration_rows, transpose_tensorpack_record,
    verify_calibration_closure,
};

struct GraphPlanEntry {
    roster_id: &'static str,
    phases: &'static [&'static str],
}

struct OptimizerPlanEntry {
    roster_id: &'static str,
    applies: &'static [u64],
}

const OPTIMIZED_GRAPH_PLAN: [GraphPlanEntry; 6] = [
    GraphPlanEntry {
        roster_id: "1a",
        phases: &["phase01"],
    },
    GraphPlanEntry {
        roster_id: "1b",
        phases: &["phase01"],
    },
    GraphPlanEntry {
        roster_id: "1-adv",
        phases: &["apply01"],
    },
    GraphPlanEntry {
        roster_id: "2a",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
    GraphPlanEntry {
        roster_id: "2b",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
    GraphPlanEntry {
        roster_id: "3",
        phases: &["apply01", "apply02", "apply03", "apply04"],
    },
];

const OPTIMIZED_OPTIMIZER_PLAN: [OptimizerPlanEntry; 4] = [
    OptimizerPlanEntry {
        roster_id: "1-adv",
        applies: &[1],
    },
    OptimizerPlanEntry {
        roster_id: "2a",
        applies: &[1, 2, 3, 4],
    },
    OptimizerPlanEntry {
        roster_id: "2b",
        applies: &[1, 2, 3, 4],
    },
    OptimizerPlanEntry {
        roster_id: "3",
        applies: &[1, 2, 3, 4],
    },
];

fn lookup_graph_plan(roster_id: &str) -> Result<&'static GraphPlanEntry, String> {
    OPTIMIZED_GRAPH_PLAN
        .iter()
        .find(|entry| entry.roster_id == roster_id)
        .ok_or_else(|| format!("unknown optimized graph scenario {roster_id}"))
}

fn lookup_optimizer_plan(roster_id: &str) -> Result<&'static OptimizerPlanEntry, String> {
    OPTIMIZED_OPTIMIZER_PLAN
        .iter()
        .find(|entry| entry.roster_id == roster_id)
        .ok_or_else(|| format!("unknown optimized optimizer scenario {roster_id}"))
}

#[rstest]
#[case::scenario_1a("1a")]
#[case::scenario_1b("1b")]
#[case::scenario_1_adversarial("1-adv")]
#[case::scenario_2a("2a")]
#[case::scenario_2b("2b")]
#[case::scenario_3("3")]
fn should_pass_canonical_graph_tol001_comparisons_when_optimized_runs_bf16_scenarios(
    #[case] roster_id: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: the authenticated golden manifest and canonical calibration slice for this scenario.
    let plan = lookup_graph_plan(roster_id)?;
    let case = GoldenCaseManifest::open(plan.roster_id, "bf16")?;
    let expected = slice_calibration_rows(
        &load_expected_inventory()?,
        Some(roster_id),
        "bf16",
        &["graph"],
    );
    // When: rust_optimized runs each graph phase on 1 and 4 workers and submits to the ONE judge.
    let report = run_graph_scenario(&case, plan.phases)?;
    // Then: observed roles close two-way against the canonical calibration slice with zero failures.
    assert_calibrated_slice("OPT_STORED_ANSWER_GRAPH", &report, &expected)?;
    Ok(())
}

#[rstest]
#[case::scenario_1_adversarial("1-adv")]
#[case::scenario_2a("2a")]
#[case::scenario_2b("2b")]
#[case::scenario_3("3")]
fn should_pass_canonical_optimizer_tol001_comparisons_when_optimized_runs_bf16_scenarios(
    #[case] roster_id: &str,
) -> Result<(), Box<dyn Error>> {
    // Given: authenticated starting states, gradients, freeze masks, and calibration slice.
    let plan = lookup_optimizer_plan(roster_id)?;
    let case = GoldenCaseManifest::open(plan.roster_id, "bf16")?;
    let expected = slice_calibration_rows(
        &load_expected_inventory()?,
        Some(roster_id),
        "bf16",
        &["masters", "moments", "cohort"],
    );
    // When: rust_optimized applies each optimizer phase on 1 and 4 workers and submits to the judge.
    let report = run_optimizer_scenario(&case, plan.applies)?;
    // Then: exact update counts and all calibrated roles match the calibration slice cleanly.
    assert!(
        report.exact_failures.is_empty(),
        "optimizer exact failures in {roster_id}: {:?}",
        report.exact_failures
    );
    assert_calibrated_slice("OPT_STORED_ANSWER_OPTIMIZER", &report, &expected)?;
    Ok(())
}

#[test]
fn should_close_complete_calibrated_inventory_when_all_six_bf16_scenarios_execute()
-> Result<(), Box<dyn Error>> {
    // Given: the complete calibrated inventory loaded directly from kamerton_canonical.
    let expected = slice_calibration_rows(&load_expected_inventory()?, None, "bf16", &[]);
    assert!(!expected.is_empty());
    let expected_checked = expected.values().filter(|&&met| met).count();
    let expected_no_evidence = expected.len() - expected_checked;
    // When: rust_optimized evaluates all 15 graph phases and all 13 optimizer phases.
    let mut combined = Vec::new();
    for entry in OPTIMIZED_GRAPH_PLAN {
        let case = GoldenCaseManifest::open(entry.roster_id, "bf16")?;
        combined.extend(run_graph_scenario(&case, entry.phases)?.outcomes);
    }
    for entry in OPTIMIZED_OPTIMIZER_PLAN {
        let case = GoldenCaseManifest::open(entry.roster_id, "bf16")?;
        let report = run_optimizer_scenario(&case, entry.applies)?;
        assert!(report.exact_failures.is_empty());
        combined.extend(report.outcomes);
    }
    // Then: two-way key equality holds against the calibration file with zero uncalibrated gaps.
    let verified = verify_calibration_closure(&combined, &expected)?;
    eprintln!(
        "OPT_STORED_ANSWER_TOTAL total={} passed={} no_evidence={}",
        expected.len(),
        verified.passed,
        verified.no_evidence
    );
    assert_eq!(verified.passed, expected_checked);
    assert_eq!(verified.no_evidence, expected_no_evidence);
    Ok(())
}

#[test]
fn should_reject_planted_graph_faults_and_fail_inventory_verifier_when_outputs_are_corrupted()
-> Result<(), Box<dyn Error>> {
    // Given: canonically judged passing native BF16 graph captures for 1b/phase01 and 1-adv/apply01.
    let case_1b = GoldenCaseManifest::open("1b", "bf16")?;
    let (baseline_1b, baseline_1b_report) =
        capture_passing_graph_baseline(&case_1b, "phase01", &["loss", "logits"])?;
    let case_adversarial = GoldenCaseManifest::open("1-adv", "bf16")?;
    let zero_role = "blocks.00000000.down_projection.weight";
    let (baseline_adversarial, _) =
        capture_passing_graph_baseline(&case_adversarial, "apply01", &[zero_role])?;
    let phase_expected = slice_calibration_phase(
        &load_expected_inventory()?,
        "1b",
        "bf16",
        "phase01",
        &["graph"],
    );
    verify_calibration_closure(&baseline_1b_report.outcomes, &phase_expected)?;
    // When: normwise, nonfinite, exact-zero, and BF16 mismatch-count faults are planted.
    let bad_loss = mutate_tensorpack_fp32_first(&baseline_1b.backward, "loss", 123.45_f32)?;
    let normwise = evaluate_graph_payloads(
        &case_1b,
        "phase01",
        &baseline_1b.forward,
        &bad_loss,
        JudgmentEnforcement::RecordAll,
    )?;
    let nan_loss = mutate_tensorpack_fp32_first(&baseline_1b.backward, "loss", f32::NAN)?;
    let nonfinite = evaluate_graph_payloads(
        &case_1b,
        "phase01",
        &baseline_1b.forward,
        &nan_loss,
        JudgmentEnforcement::RecordAll,
    )?;
    let nonzero_gradient =
        mutate_tensorpack_fp32_first(&baseline_adversarial.backward, zero_role, f32::from_bits(1))?;
    let exact_zero = evaluate_graph_payloads(
        &case_adversarial,
        "apply01",
        &baseline_adversarial.forward,
        &nonzero_gradient,
        JudgmentEnforcement::RecordAll,
    )?;
    let prefix_indices: Vec<usize> = (0..64).collect();
    let bad_logits =
        mutate_tensorpack_bf16_codes(&baseline_1b.forward, "logits", &prefix_indices, 1)?;
    let bf16_count = evaluate_graph_payloads(
        &case_1b,
        "phase01",
        &bad_logits,
        &baseline_1b.backward,
        JudgmentEnforcement::RecordAll,
    )?;
    // Then: canonical judge rejects each specific planted role and phase-scoped closure refuses it.
    assert!(normwise.role_failed_with("graph", "loss", "normwise_limit"));
    assert!(nonfinite.role_failed_with("graph", "loss", "nonfinite_candidate"));
    assert!(exact_zero.role_failed_with("graph", zero_role, "exact_zero"));
    assert!(bf16_count.role_failed_with("graph", "logits", "bf16_mismatch_count"));
    let closure_error = verify_calibration_closure(&normwise.outcomes, &phase_expected)
        .err()
        .ok_or("planted graph fault unexpectedly passed phase closure")?;
    assert!(
        closure_error.contains("canonical TOL-001 failure") && closure_error.contains("loss"),
        "unexpected graph closure error: {closure_error}"
    );
    Ok(())
}

#[test]
fn should_refuse_control_gap_shape_and_dtype_faults_via_canonical_judge()
-> Result<(), Box<dyn Error>> {
    // Given: passing 1a/phase01 captures and a non-square backward role marked NoEvidence.
    let case_1a = GoldenCaseManifest::open("1a", "bf16")?;
    let baseline = capture_graph_phase(&case_1a, "phase01")?;
    let report = run_graph_scenario(&case_1a, &["phase01"])?;
    let control_gap_role = find_non_square_control_gap_role(&report.outcomes, &baseline.backward)?;
    // When: that control-gap role is reshaped or retyped to Unsigned32.
    let reshaped = transpose_tensorpack_record(&baseline.backward, &control_gap_role)?;
    let retyped = retype_tensorpack_record(
        &baseline.backward,
        &control_gap_role,
        ElementDataType::Unsigned32,
    )?;
    let shape_error = compare_graph_phase(
        &case_1a.manifest_reference,
        "bf16",
        "phase01",
        &baseline.forward,
        &reshaped,
    );
    let dtype_error = compare_graph_phase(
        &case_1a.manifest_reference,
        "bf16",
        "phase01",
        &baseline.forward,
        &retyped,
    );
    // Then: canonical shape and dtype guards refuse even on control-gap NoEvidence roles.
    assert!(
        shape_error
            .is_err_and(|error_message| error_message.contains("exact dtype or shape differs"))
    );
    assert!(
        dtype_error
            .is_err_and(|error_message| error_message.contains("observed storage dtype differs"))
    );
    Ok(())
}

fn evaluate_corrupted_state_tensorpack(
    case: &GoldenCaseManifest,
    members: &[Vec<u8>; 4],
    record_name: &str,
    replacement: f32,
) -> Result<stored_answer_suite::SliceReport, String> {
    let corrupted_state = mutate_tensorpack_fp32_first(&members[2], record_name, replacement)?;
    let replaced_members = replace_optimizer_state_tensorpack(members, corrupted_state)?;
    evaluate_optimizer_payloads(case, 1, &replaced_members, JudgmentEnforcement::RecordAll)
}

#[test]
fn should_reject_planted_optimizer_faults_and_fail_inventory_verifier_when_state_is_corrupted()
-> Result<(), Box<dyn Error>> {
    // Given: canonically judged passing native BF16 optimizer bundles for 1-adv, 3, and 2a.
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
    let case_adversarial = GoldenCaseManifest::open("1-adv", "bf16")?;
    let (baseline_adversarial, baseline_adversarial_report) =
        capture_passing_optimizer_baseline(&case_adversarial, 1, &[master, zero_moment])?;
    let case_3 = GoldenCaseManifest::open("3", "bf16")?;
    let (baseline_3, _) = capture_passing_optimizer_baseline(&case_3, 1, &[q8_moment])?;
    let case_2a = GoldenCaseManifest::open("2a", "bf16")?;
    let _baseline_2a = capture_passing_optimizer_baseline(&case_2a, 1, &[cohort])?;
    let apply02_2a = capture_optimizer_phase(&case_2a, 2)?;
    let phase_expected = slice_calibration_phase(
        &load_expected_inventory()?,
        "1-adv",
        "bf16",
        "apply01",
        &["masters", "moments", "cohort"],
    );
    verify_calibration_closure(&baseline_adversarial_report.outcomes, &phase_expected)?;
    // When: master weight, q8 scale, frozen moment, and wrong update step faults are planted.
    let mut bad_master = baseline_adversarial.members.clone();
    bad_master[0] =
        mutate_tensorpack_fp32_first(&baseline_adversarial.members[0], master.role, 100.0_f32)?;
    let master_report = evaluate_optimizer_payloads(
        &case_adversarial,
        1,
        &bad_master,
        JudgmentEnforcement::RecordAll,
    )?;
    let q8_report = evaluate_corrupted_state_tensorpack(
        &case_3,
        &baseline_3.members,
        "blocks.00000000.up_projection.weight.first_moment.moment_scale",
        50.0_f32,
    )?;
    let zero_report = evaluate_corrupted_state_tensorpack(
        &case_adversarial,
        &baseline_adversarial.members,
        zero_moment.role,
        f32::from_bits(1),
    )?;
    let step_report = evaluate_optimizer_payloads(
        &case_2a,
        1,
        &apply02_2a.members,
        JudgmentEnforcement::RecordAll,
    )?;
    // Then: canonical judge rejects every specific planted role and phase-scoped closure refuses it.
    assert!(master_report.role_failed_with(master.family, master.role, "normwise_limit"));
    assert!(q8_report.role_failed_with(q8_moment.family, q8_moment.role, "normwise_limit"));
    assert!(zero_report.role_failed_with(zero_moment.family, zero_moment.role, "exact_zero"));
    assert!(step_report.role_failed_with(cohort.family, cohort.role, "exact_cohort_product"));
    assert_eq!(
        step_report.exact_failures,
        vec!["exact_update_count".to_owned()]
    );
    let closure_error = verify_calibration_closure(&master_report.outcomes, &phase_expected)
        .err()
        .ok_or("planted optimizer master fault unexpectedly passed phase closure")?;
    assert!(
        closure_error.contains("canonical TOL-001 failure") && closure_error.contains(master.role),
        "unexpected optimizer closure error: {closure_error}"
    );
    Ok(())
}
