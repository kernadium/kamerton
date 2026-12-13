//! Six-scenario BF16 stored-answer `TOL-001` comparison suite for `rust_burn`, routed through
//! the ONE canonical Python judge (`kamerton_canonical`) with dynamic calibration closure.

#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "support/burn_stored_answers/runner.rs"]
mod runner;
#[cfg(any(feature = "cpu", feature = "rocm"))]
#[path = "../../test_support/stored_answer_suite.rs"]
mod stored_answer_suite;

#[cfg(any(feature = "cpu", feature = "rocm"))]
mod suite {
    use std::collections::{BTreeMap, BTreeSet};
    use std::error::Error;

    use kamerton_contracts::v1::ElementDataType;
    use rstest::rstest;

    use super::runner::{
        BurnRouteSelection, capture_graph_phase, capture_optimizer_phase, run_graph_scenario,
        run_optimizer_scenario,
    };
    use super::stored_answer_suite::{
        GoldenCaseManifest, JudgmentEnforcement, SliceReport, StoredRoleKey, TargetedRole,
        assert_calibrated_slice, evaluate_graph_payloads, evaluate_optimizer_payloads,
        find_non_square_control_gap_role, load_expected_inventory, mutate_tensorpack_bf16_codes,
        mutate_tensorpack_fp32_first, replace_optimizer_state_tensorpack, retype_tensorpack_record,
        slice_calibration_phase, slice_calibration_rows, transpose_tensorpack_record,
        verify_calibration_closure,
    };

    const OPTIMIZER_FAMILIES: [&str; 3] = ["masters", "moments", "cohort"];

    fn distinct_phases(rows: &BTreeMap<StoredRoleKey, bool>) -> Vec<String> {
        let unique: BTreeSet<String> = rows.keys().map(|key| key.phase_id.clone()).collect();
        unique.into_iter().collect()
    }

    fn execute_and_close_graph(
        route: BurnRouteSelection,
        roster_id: &str,
        inventory: &BTreeMap<StoredRoleKey, bool>,
    ) -> Result<SliceReport, String> {
        let case = GoldenCaseManifest::open(roster_id, "bf16")?;
        let expected = slice_calibration_rows(inventory, Some(roster_id), "bf16", &["graph"]);
        let phases = distinct_phases(&expected);
        let report = run_graph_scenario(&case, route, &phases)?;
        let label = format!("BURN_STORED_ANSWER_GRAPH route={}", route.label());
        assert_calibrated_slice(&label, &report, &expected)?;
        Ok(report)
    }

    fn execute_and_close_optimizer(
        route: BurnRouteSelection,
        roster_id: &str,
        inventory: &BTreeMap<StoredRoleKey, bool>,
    ) -> Result<SliceReport, String> {
        let case = GoldenCaseManifest::open(roster_id, "bf16")?;
        let expected =
            slice_calibration_rows(inventory, Some(roster_id), "bf16", &OPTIMIZER_FAMILIES);
        let phases = distinct_phases(&expected);
        let report = run_optimizer_scenario(&case, route, &phases)?;
        if !report.exact_failures.is_empty() {
            return Err(format!(
                "exact optimizer failures on {}/{roster_id}: {:?}",
                route.label(),
                report.exact_failures
            ));
        }
        let label = format!("BURN_STORED_ANSWER_OPTIMIZER route={}", route.label());
        assert_calibrated_slice(&label, &report, &expected)?;
        Ok(report)
    }

    fn close_full_bf16_inventory(route: BurnRouteSelection) -> Result<(), String> {
        let inventory = load_expected_inventory()?;
        let expected_bf16 = slice_calibration_rows(&inventory, None, "bf16", &[]);
        let graph_rosters: BTreeSet<&str> = expected_bf16
            .keys()
            .filter(|key| key.family == "graph")
            .map(|key| key.roster_id.as_str())
            .collect();
        let optimizer_rosters: BTreeSet<&str> = expected_bf16
            .keys()
            .filter(|key| key.family != "graph")
            .map(|key| key.roster_id.as_str())
            .collect();
        let mut observed = Vec::new();
        for roster_id in graph_rosters {
            observed.extend(execute_and_close_graph(route, roster_id, &inventory)?.outcomes);
        }
        for roster_id in optimizer_rosters {
            observed.extend(execute_and_close_optimizer(route, roster_id, &inventory)?.outcomes);
        }
        let closure = verify_calibration_closure(&observed, &expected_bf16)?;
        let expected_pass = expected_bf16.values().filter(|&&met| met).count();
        let expected_no_evidence = expected_bf16.len() - expected_pass;
        assert_eq!(closure.passed, expected_pass);
        assert_eq!(closure.no_evidence, expected_no_evidence);
        eprintln!(
            "BURN_STORED_ANSWER_TOTAL route={} total={} passed={} no_evidence={}",
            route.label(),
            expected_bf16.len(),
            closure.passed,
            closure.no_evidence
        );
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[rstest]
    #[case::scenario_1a("1a")]
    #[case::scenario_1b("1b")]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_graph_tol001_comparisons_when_burn_flex_runs_bf16_scenarios(
        #[case] roster_id: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated BF16 golden manifest and dynamic calibration inventory.
        let inventory = load_expected_inventory()?;
        // When: rust_burn executes the scenario twice on CPU Flex and submits to the ONE judge.
        let report = execute_and_close_graph(BurnRouteSelection::FlexCpu, roster_id, &inventory)?;
        // Then: every calibrated role closed cleanly against the canonical registry.
        assert!(!report.outcomes.is_empty());
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[rstest]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_optimizer_tol001_comparisons_when_burn_flex_runs_bf16_scenarios(
        #[case] roster_id: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated starting states, gradients, freeze masks, and calibration slice.
        let inventory = load_expected_inventory()?;
        // When: rust_burn applies every step twice on CPU Flex and submits to the ONE judge.
        let report =
            execute_and_close_optimizer(BurnRouteSelection::FlexCpu, roster_id, &inventory)?;
        // Then: every calibrated master, moment, and cohort role closed cleanly.
        assert!(!report.outcomes.is_empty());
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn should_close_complete_bf16_calibration_inventory_when_burn_flex_runs_all_scenarios()
    -> Result<(), Box<dyn Error>> {
        // Given: all six BF16 scenarios and the full canonical calibration registry.
        // When: Burn CPU Flex executes every graph phase and optimizer apply end to end.
        let closure = close_full_bf16_inventory(BurnRouteSelection::FlexCpu);
        // Then: observed roles close two-way with zero failures against registered_calibration_rows.
        closure?;
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn should_refuse_control_gap_shape_and_dtype_faults_when_burn_flex_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: an authentic passing Burn Flex phase01 capture and a non-square NoEvidence role.
        let case = GoldenCaseManifest::open("1a", "bf16")?;
        let baseline = capture_graph_phase(&case, BurnRouteSelection::FlexCpu, "phase01")?;
        let baseline_report = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward,
            &baseline.backward,
            JudgmentEnforcement::EnforcePassing,
        )?;
        let control_gap_role =
            find_non_square_control_gap_role(&baseline_report.outcomes, &baseline.backward)?;
        let wrong_dtype = retype_tensorpack_record(
            &baseline.backward,
            &control_gap_role,
            ElementDataType::Unsigned32,
        )?;
        let wrong_shape = transpose_tensorpack_record(&baseline.backward, &control_gap_role)?;
        // When: control-gap dtype and shape corruptions are submitted to the ONE canonical judge.
        let dtype_result = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward,
            &wrong_dtype,
            JudgmentEnforcement::EnforcePassing,
        );
        let shape_result = evaluate_graph_payloads(
            &case,
            "phase01",
            &baseline.forward,
            &wrong_shape,
            JudgmentEnforcement::EnforcePassing,
        );
        // Then: the canonical judge refuses shape and dtype faults even on a control-gap role.
        assert!(
            dtype_result.is_err_and(|message| message.contains("observed storage dtype differs"))
        );
        assert!(
            shape_result.is_err_and(|message| message.contains("exact dtype or shape differs"))
        );
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn should_reject_planted_graph_fault_when_burn_flex_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: an unmutated Burn Flex passing baseline for graph 1b/phase01.
        let logits_role = TargetedRole::new("graph", "logits");
        let inventory = load_expected_inventory()?;
        let graph_case = GoldenCaseManifest::open("1b", "bf16")?;
        let graph_expected =
            slice_calibration_phase(&inventory, "1b", "bf16", "phase01", &["graph"]);
        let graph_baseline =
            capture_graph_phase(&graph_case, BurnRouteSelection::FlexCpu, "phase01")?;
        let baseline_graph_report = evaluate_graph_payloads(
            &graph_case,
            "phase01",
            &graph_baseline.forward,
            &graph_baseline.backward,
            JudgmentEnforcement::EnforcePassing,
        )?;
        assert!(baseline_graph_report.role_passed(logits_role.family, logits_role.role));
        verify_calibration_closure(&baseline_graph_report.outcomes, &graph_expected)?;

        // When: `logits` is corrupted with 64 bumped BF16 words.
        let corrupted_indices: Vec<usize> = (0..64).collect();
        let corrupted_forward = mutate_tensorpack_bf16_codes(
            &graph_baseline.forward,
            logits_role.role,
            &corrupted_indices,
            1,
        )?;
        let corrupted_graph_report = evaluate_graph_payloads(
            &graph_case,
            "phase01",
            &corrupted_forward,
            &graph_baseline.backward,
            JudgmentEnforcement::RecordAll,
        )?;

        // Then: the planted `logits` role fails specifically and breaks phase-scoped closure.
        assert!(corrupted_graph_report.role_failed_with(
            logits_role.family,
            logits_role.role,
            "bf16_mismatch_count"
        ));
        let graph_closure_error =
            verify_calibration_closure(&corrupted_graph_report.outcomes, &graph_expected)
                .err()
                .ok_or("planted graph fault unexpectedly passed calibration closure")?;
        assert!(
            graph_closure_error.contains("canonical TOL-001 failure")
                && graph_closure_error.contains(logits_role.role),
            "unexpected graph closure error: {graph_closure_error}"
        );
        Ok(())
    }

    #[cfg(feature = "cpu")]
    #[test]
    fn should_reject_planted_optimizer_faults_when_burn_flex_outputs_are_corrupted()
    -> Result<(), Box<dyn Error>> {
        // Given: an unmutated Burn Flex passing baseline for optimizer 2a/apply01.
        let master_role = TargetedRole::new("masters", "input_projection.weight");
        let moment_role = TargetedRole::new("moments", "input_projection.weight.first_moment");
        let inventory = load_expected_inventory()?;
        let optimizer_case = GoldenCaseManifest::open("2a", "bf16")?;
        let optimizer_expected =
            slice_calibration_phase(&inventory, "2a", "bf16", "apply01", &OPTIMIZER_FAMILIES);
        let optimizer_baseline =
            capture_optimizer_phase(&optimizer_case, BurnRouteSelection::FlexCpu, 1)?;
        let baseline_optimizer_report = evaluate_optimizer_payloads(
            &optimizer_case,
            1,
            &optimizer_baseline,
            JudgmentEnforcement::EnforcePassing,
        )?;
        assert!(baseline_optimizer_report.exact_failures.is_empty());
        assert!(baseline_optimizer_report.role_passed(master_role.family, master_role.role));
        assert!(baseline_optimizer_report.role_passed(moment_role.family, moment_role.role));
        verify_calibration_closure(&baseline_optimizer_report.outcomes, &optimizer_expected)?;

        // When: specific master and optimizer-moment roles are corrupted.
        let mut corrupted_master_members = optimizer_baseline.clone();
        corrupted_master_members[0] =
            mutate_tensorpack_fp32_first(&optimizer_baseline[0], master_role.role, 100.0_f32)?;
        let corrupted_master_report = evaluate_optimizer_payloads(
            &optimizer_case,
            1,
            &corrupted_master_members,
            JudgmentEnforcement::RecordAll,
        )?;
        let corrupted_moment_pack =
            mutate_tensorpack_fp32_first(&optimizer_baseline[2], moment_role.role, 100.0_f32)?;
        let corrupted_moment_members =
            replace_optimizer_state_tensorpack(&optimizer_baseline, corrupted_moment_pack)?;
        let corrupted_moment_report = evaluate_optimizer_payloads(
            &optimizer_case,
            1,
            &corrupted_moment_members,
            JudgmentEnforcement::RecordAll,
        )?;

        // Then: each planted role fails specifically and fails phase-scoped calibration closure.
        assert!(corrupted_master_report.role_failed_with(
            master_role.family,
            master_role.role,
            "normwise_limit"
        ));
        let optimizer_closure_error =
            verify_calibration_closure(&corrupted_master_report.outcomes, &optimizer_expected)
                .err()
                .ok_or("planted optimizer fault unexpectedly passed calibration closure")?;
        assert!(
            optimizer_closure_error.contains("canonical TOL-001 failure")
                && optimizer_closure_error.contains(master_role.role),
            "unexpected optimizer closure error: {optimizer_closure_error}"
        );
        assert!(corrupted_moment_report.role_failed_with(
            moment_role.family,
            moment_role.role,
            "normwise_limit"
        ));
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[rstest]
    #[case::scenario_1a("1a")]
    #[case::scenario_1b("1b")]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_graph_tol001_comparisons_when_burn_rocm_runs_bf16_scenarios(
        #[case] roster_id: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated BF16 golden manifest and dynamic calibration inventory.
        let inventory = load_expected_inventory()?;
        // When: rust_burn executes the scenario twice on AMD ROCm GPU and submits to the ONE judge.
        let report = execute_and_close_graph(BurnRouteSelection::RocmGpu, roster_id, &inventory)?;
        // Then: every calibrated role closed cleanly against the canonical registry.
        assert!(!report.outcomes.is_empty());
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[rstest]
    #[case::scenario_1_adversarial("1-adv")]
    #[case::scenario_2a("2a")]
    #[case::scenario_2b("2b")]
    #[case::scenario_3("3")]
    fn should_pass_canonical_optimizer_tol001_comparisons_when_burn_rocm_runs_bf16_scenarios(
        #[case] roster_id: &str,
    ) -> Result<(), Box<dyn Error>> {
        // Given: authenticated starting states, gradients, freeze masks, and calibration slice.
        let inventory = load_expected_inventory()?;
        // When: rust_burn applies every step twice on AMD ROCm GPU and submits to the ONE judge.
        let report =
            execute_and_close_optimizer(BurnRouteSelection::RocmGpu, roster_id, &inventory)?;
        // Then: every calibrated master, moment, and cohort role closed cleanly.
        assert!(!report.outcomes.is_empty());
        Ok(())
    }

    #[cfg(feature = "rocm")]
    #[test]
    fn should_close_complete_bf16_calibration_inventory_when_burn_rocm_runs_all_scenarios()
    -> Result<(), Box<dyn Error>> {
        // Given: all six BF16 scenarios and the full canonical calibration registry.
        // When: Burn AMD ROCm GPU executes every graph phase and optimizer apply end to end.
        let closure = close_full_bf16_inventory(BurnRouteSelection::RocmGpu);
        // Then: observed roles close two-way with zero failures against registered_calibration_rows.
        closure?;
        Ok(())
    }
}
