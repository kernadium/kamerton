//! Six-scenario BF16 stored-answer `TOL-001` comparison suite for `rust_cubecl`, routed through
//! the ONE canonical Python judge (`kamerton_canonical`) with dynamic calibration closure.

#![cfg(not(target_family = "wasm"))]

#[path = "support/cubecl_stored_answers/runner.rs"]
mod runner;
#[path = "../../test_support/stored_answer_suite.rs"]
mod stored_answer_suite;

mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::error::Error;

    use kamerton_contracts::v1::ElementDataType;
    use rstest::rstest;

    use super::runner::{
        CubeClRoute, capture_cubecl_graph_phase, capture_cubecl_optimizer_apply,
        run_graph_scenario, run_optimizer_scenario,
    };
    use super::stored_answer_suite::{
        CalibrationClosure, GoldenCaseManifest, JudgmentEnforcement, SliceReport, StoredRoleKey,
        TargetedRole, assert_calibrated_slice, evaluate_graph_payloads,
        evaluate_optimizer_payloads, find_non_square_control_gap_role, load_expected_inventory,
        mutate_tensorpack_bf16_codes, mutate_tensorpack_fp32_first,
        replace_optimizer_state_tensorpack, retype_tensorpack_record, slice_calibration_phase,
        slice_calibration_rows, transpose_tensorpack_record, verify_calibration_closure,
    };

    const OPTIMIZER_ROLE_FAMILIES: [&str; 3] = ["masters", "moments", "cohort"];

    fn ordered_phase_ids(rows: &BTreeMap<StoredRoleKey, bool>) -> Vec<String> {
        let unique: BTreeSet<String> = rows.keys().map(|entry| entry.phase_id.clone()).collect();
        unique.into_iter().collect()
    }

    fn evaluate_graph_scenario(
        route: CubeClRoute,
        scenario: &str,
        registry: &BTreeMap<StoredRoleKey, bool>,
    ) -> Result<(SliceReport, CalibrationClosure), String> {
        let case = GoldenCaseManifest::open(scenario, "bf16")?;
        let expected = slice_calibration_rows(registry, Some(scenario), "bf16", &["graph"]);
        let phases = ordered_phase_ids(&expected);
        let report = run_graph_scenario(&case, route, &phases)?;
        let label = format!("CUBECL_STORED_ANSWER_GRAPH route={}", route.label());
        let summary = assert_calibrated_slice(&label, &report, &expected)?;
        Ok((report, summary))
    }

    fn evaluate_optimizer_scenario(
        route: CubeClRoute,
        scenario: &str,
        registry: &BTreeMap<StoredRoleKey, bool>,
    ) -> Result<(SliceReport, CalibrationClosure), String> {
        let case = GoldenCaseManifest::open(scenario, "bf16")?;
        let expected =
            slice_calibration_rows(registry, Some(scenario), "bf16", &OPTIMIZER_ROLE_FAMILIES);
        let phases = ordered_phase_ids(&expected);
        let report = run_optimizer_scenario(&case, route, &phases)?;
        if !report.exact_failures.is_empty() {
            return Err(format!(
                "exact optimizer failures on {}/{scenario}: {:?}",
                route.label(),
                report.exact_failures
            ));
        }
        let label = format!("CUBECL_STORED_ANSWER_OPTIMIZER route={}", route.label());
        let summary = assert_calibrated_slice(&label, &report, &expected)?;
        Ok((report, summary))
    }

    fn evaluate_full_bf16_suite(
        route: CubeClRoute,
    ) -> Result<(CalibrationClosure, usize, usize), String> {
        let registry = load_expected_inventory()?;
        let bf16_rows = slice_calibration_rows(&registry, None, "bf16", &[]);
        let mut all_outcomes = Vec::new();
        for scenario in ["1a", "1b", "1-adv", "2a", "2b", "3"] {
            let (report, _) = evaluate_graph_scenario(route, scenario, &registry)?;
            all_outcomes.extend(report.outcomes);
        }
        for scenario in ["1-adv", "2a", "2b", "3"] {
            let (report, _) = evaluate_optimizer_scenario(route, scenario, &registry)?;
            all_outcomes.extend(report.outcomes);
        }
        let summary = verify_calibration_closure(&all_outcomes, &bf16_rows)?;
        let expected_pass = bf16_rows.values().filter(|&&met| met).count();
        let expected_gap = bf16_rows.len() - expected_pass;
        eprintln!(
            "CUBECL_STORED_ANSWER_TOTAL route={} total={} passed={} no_evidence={}",
            route.label(),
            bf16_rows.len(),
            summary.passed,
            summary.no_evidence
        );
        Ok((summary, expected_pass, expected_gap))
    }

    #[rstest]
    #[case::scenario_1a("1a")]
    #[case::scenario_1b("1b")]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_graph_tol001_comparisons_when_cubecl_cpu_runs_bf16_scenarios(
        #[case] scenario: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated BF16 golden manifest and dynamic calibration inventory.
        let registry = load_expected_inventory()?;
        // When: rust_cubecl executes the scenario twice on CPU reference and submits to the ONE judge.
        let (report, summary) =
            evaluate_graph_scenario(CubeClRoute::CpuReference, scenario, &registry)?;
        // Then: every calibrated graph role closes cleanly against registered_calibration_rows.
        assert!(!report.outcomes.is_empty());
        assert_eq!(summary.passed + summary.no_evidence, report.outcomes.len());
        Ok(())
    }

    #[rstest]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_optimizer_tol001_comparisons_when_cubecl_cpu_runs_bf16_scenarios(
        #[case] scenario: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated starting states, gradients, freeze masks, and calibration rows.
        let registry = load_expected_inventory()?;
        // When: rust_cubecl applies each step twice on CPU reference and submits to the ONE judge.
        let (report, summary) =
            evaluate_optimizer_scenario(CubeClRoute::CpuReference, scenario, &registry)?;
        // Then: every calibrated master, moment, and cohort role closes cleanly.
        assert!(!report.outcomes.is_empty());
        assert_eq!(summary.passed + summary.no_evidence, report.outcomes.len());
        Ok(())
    }

    #[test]
    fn should_close_complete_bf16_calibration_inventory_when_cubecl_cpu_runs_all_scenarios()
    -> Result<(), Box<dyn Error>> {
        // Given: all six BF16 scenarios and the complete canonical calibration inventory.
        // When: rust_cubecl CPU reference executes every graph phase and optimizer apply end to end.
        let (summary, expected_pass, expected_gap) =
            evaluate_full_bf16_suite(CubeClRoute::CpuReference)?;
        // Then: observed roles close two-way with zero failures against registered_calibration_rows.
        assert_eq!(summary.passed, expected_pass);
        assert_eq!(summary.no_evidence, expected_gap);
        Ok(())
    }

    #[test]
    fn should_refuse_control_gap_shape_and_dtype_faults_when_cubecl_cpu_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: a passing CubeCL CPU capture of 1a/phase01 and a non-square control-gap tensor.
        let case = GoldenCaseManifest::open("1a", "bf16")?;
        let baseline = capture_cubecl_graph_phase(&case, CubeClRoute::CpuReference, "phase01")?;
        let baseline_report = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward_pack,
            &baseline.backward_pack,
            JudgmentEnforcement::EnforcePassing,
        )?;
        let gap_tensor =
            find_non_square_control_gap_role(&baseline_report.outcomes, &baseline.backward_pack)?;
        let retyped = retype_tensorpack_record(
            &baseline.backward_pack,
            &gap_tensor,
            ElementDataType::Unsigned32,
        )?;
        let transposed = transpose_tensorpack_record(&baseline.backward_pack, &gap_tensor)?;
        // When: dtype and shape corruptions on that control-gap role reach the ONE canonical judge.
        let dtype_outcome = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward_pack,
            &retyped,
            JudgmentEnforcement::EnforcePassing,
        );
        let shape_outcome = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward_pack,
            &transposed,
            JudgmentEnforcement::EnforcePassing,
        );
        // Then: the canonical judge refuses both dtype and shape faults on control-gap roles.
        assert!(dtype_outcome.is_err_and(|text| text.contains("observed storage dtype differs")));
        assert!(shape_outcome.is_err_and(|text| text.contains("exact dtype or shape differs")));
        Ok(())
    }

    #[test]
    fn should_reject_planted_graph_fault_when_cubecl_cpu_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: a passing CubeCL CPU baseline for graph 1a/phase01.
        let prediction_role = TargetedRole::new("graph", "prediction");
        let registry = load_expected_inventory()?;
        let graph_case = GoldenCaseManifest::open("1a", "bf16")?;
        let graph_rows = slice_calibration_phase(&registry, "1a", "bf16", "phase01", &["graph"]);
        let graph_baseline =
            capture_cubecl_graph_phase(&graph_case, CubeClRoute::CpuReference, "phase01")?;
        let graph_baseline_report = evaluate_graph_payloads(
            &graph_case,
            "phase01",
            &graph_baseline.forward_pack,
            &graph_baseline.backward_pack,
            JudgmentEnforcement::EnforcePassing,
        )?;
        assert!(graph_baseline_report.role_passed(prediction_role.family, prediction_role.role));
        verify_calibration_closure(&graph_baseline_report.outcomes, &graph_rows)?;

        // When: `prediction` is corrupted with 16 shifted BF16 words.
        let corrupted_indices: Vec<usize> = (0..16).collect();
        let corrupted_forward = mutate_tensorpack_bf16_codes(
            &graph_baseline.forward_pack,
            prediction_role.role,
            &corrupted_indices,
            64,
        )?;
        let corrupted_graph_report = evaluate_graph_payloads(
            &graph_case,
            "phase01",
            &corrupted_forward,
            &graph_baseline.backward_pack,
            JudgmentEnforcement::RecordAll,
        )?;

        // Then: `prediction` fails specifically and breaks two-way calibration closure.
        assert!(corrupted_graph_report.role_failed_with(
            prediction_role.family,
            prediction_role.role,
            "normwise_limit"
        ));
        let graph_closure_error =
            verify_calibration_closure(&corrupted_graph_report.outcomes, &graph_rows)
                .err()
                .ok_or("planted prediction fault unexpectedly passed calibration closure")?;
        assert!(
            graph_closure_error.contains("canonical TOL-001 failure")
                && graph_closure_error.contains(prediction_role.role),
            "unexpected graph closure error: {graph_closure_error}"
        );
        Ok(())
    }

    #[test]
    fn should_reject_planted_q8_optimizer_faults_when_cubecl_cpu_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: a passing CubeCL CPU baseline for Q8 optimizer 3/apply01.
        let master_role = TargetedRole::new("masters", "input_projection.weight");
        let q8_moment_role = TargetedRole::new(
            "moments",
            "blocks.00000000.up_projection.weight.first_moment",
        );
        let registry = load_expected_inventory()?;
        let q8_case = GoldenCaseManifest::open("3", "bf16")?;
        let q8_rows =
            slice_calibration_phase(&registry, "3", "bf16", "apply01", &OPTIMIZER_ROLE_FAMILIES);
        let q8_baseline = capture_cubecl_optimizer_apply(&q8_case, CubeClRoute::CpuReference, 1)?;
        let q8_baseline_report = evaluate_optimizer_payloads(
            &q8_case,
            1,
            &q8_baseline,
            JudgmentEnforcement::EnforcePassing,
        )?;
        assert!(q8_baseline_report.exact_failures.is_empty());
        assert!(q8_baseline_report.role_passed(master_role.family, master_role.role));
        assert!(q8_baseline_report.role_passed(q8_moment_role.family, q8_moment_role.role));
        verify_calibration_closure(&q8_baseline_report.outcomes, &q8_rows)?;

        // When: specific Q8 master and Q8 moment-scale roles are corrupted.
        let mut corrupted_master_members = q8_baseline.clone();
        corrupted_master_members[0] =
            mutate_tensorpack_fp32_first(&q8_baseline[0], master_role.role, 100.0_f32)?;
        let corrupted_master_report = evaluate_optimizer_payloads(
            &q8_case,
            1,
            &corrupted_master_members,
            JudgmentEnforcement::RecordAll,
        )?;
        let corrupted_q8_pack = mutate_tensorpack_fp32_first(
            &q8_baseline[2],
            "blocks.00000000.up_projection.weight.first_moment.moment_scale",
            50.0_f32,
        )?;
        let corrupted_q8_members =
            replace_optimizer_state_tensorpack(&q8_baseline, corrupted_q8_pack)?;
        let corrupted_q8_report = evaluate_optimizer_payloads(
            &q8_case,
            1,
            &corrupted_q8_members,
            JudgmentEnforcement::RecordAll,
        )?;

        // Then: each planted role fails specifically and breaks two-way calibration closure.
        assert!(corrupted_master_report.role_failed_with(
            master_role.family,
            master_role.role,
            "normwise_limit"
        ));
        let master_closure_error =
            verify_calibration_closure(&corrupted_master_report.outcomes, &q8_rows)
                .err()
                .ok_or("planted master fault unexpectedly passed calibration closure")?;
        assert!(
            master_closure_error.contains("canonical TOL-001 failure")
                && master_closure_error.contains(master_role.role),
            "unexpected master closure error: {master_closure_error}"
        );
        assert!(corrupted_q8_report.role_failed_with(
            q8_moment_role.family,
            q8_moment_role.role,
            "normwise_limit"
        ));
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[rstest]
    #[case::scenario_1a("1a")]
    #[case::scenario_1b("1b")]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_graph_tol001_comparisons_when_cubecl_hip_runs_bf16_scenarios(
        #[case] scenario: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated BF16 golden manifest and dynamic calibration inventory.
        let registry = load_expected_inventory()?;
        // When: rust_cubecl executes the scenario twice on AMD HIP GPU and submits to the ONE judge.
        let (report, summary) = evaluate_graph_scenario(CubeClRoute::HipGpu, scenario, &registry)?;
        // Then: every calibrated graph role closes cleanly against registered_calibration_rows.
        assert!(!report.outcomes.is_empty());
        assert_eq!(summary.passed + summary.no_evidence, report.outcomes.len());
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[rstest]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_optimizer_tol001_comparisons_when_cubecl_hip_runs_bf16_scenarios(
        #[case] scenario: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated starting states, gradients, freeze masks, and calibration rows.
        let registry = load_expected_inventory()?;
        // When: rust_cubecl applies each step twice on AMD HIP GPU and submits to the ONE judge.
        let (report, summary) =
            evaluate_optimizer_scenario(CubeClRoute::HipGpu, scenario, &registry)?;
        // Then: every calibrated master, moment, and cohort role closes cleanly.
        assert!(!report.outcomes.is_empty());
        assert_eq!(summary.passed + summary.no_evidence, report.outcomes.len());
        Ok(())
    }

    #[cfg(feature = "hip")]
    #[test]
    fn should_close_complete_bf16_calibration_inventory_when_cubecl_hip_runs_all_scenarios()
    -> Result<(), Box<dyn Error>> {
        // Given: all six BF16 scenarios and the complete canonical calibration inventory.
        // When: rust_cubecl AMD HIP GPU executes every graph phase and optimizer apply end to end.
        let (summary, expected_pass, expected_gap) = evaluate_full_bf16_suite(CubeClRoute::HipGpu)?;
        // Then: observed roles close two-way with zero failures against registered_calibration_rows.
        assert_eq!(summary.passed, expected_pass);
        assert_eq!(summary.no_evidence, expected_gap);
        Ok(())
    }
}
