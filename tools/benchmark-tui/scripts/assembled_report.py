"""A schema-valid `report --json` envelope with synthetic values; no real measurement is shown.

A current-format result bundle needs a benchmark run, which the TUI work may not start. This
envelope therefore uses the train-session report shape the published schema admits, with identities
that say "fixture" on purpose, so a screenshot cannot be mistaken for a result. The recorder
validates it against benchmarks/schemas/command-envelope.schema.json.
"""

from __future__ import annotations

FIXTURE_ENGINE = "fixture_engine"
TRAIN_SESSION_BASIS = "ordinary_train_session_completed_work_v1"
TRAIN_SESSION_POLICY = "session_time_budget"
SESSION_TIMING_SCOPE = "ordinary_session_completed_work_batch_external_ack"
LOAD_SCOPE = (
    "harness_before_Popen_through_fully_received_READY_"
    "including_spawn_guard_exec_and_engine_loading"
)
PRECISION_RULE = {
    "maximum_ratio": "0.10",
    "metric": "observed_range_over_median",
    "positive_estimates_required": True,
}
NOT_ASSESSED = {
    "cohorts": [],
    "cost_exception": {
        "reason": "qualified_paired_repeatability_cost_evidence_not_bound",
        "status": "not_assessed",
    },
    "fix_required": False,
    "reason": "fewer_than_two_comparable_independent_executions",
    "required_target": "repeatable",
    "scope": "same_route_same_work_observed_executions_not_cross_engine_proof",
    "status": "not_assessed",
}


def assemble_measurement_report(job_id: str) -> dict[str, object]:
    execution: dict[str, object] = {
        "accumulation_dtype": "fp32",
        "backend_id": "cpu_simd",
        "compute_dtype": "bf16",
        "configuration_id": "fixture_engine_cpu_simd_bf16",
        "device_id": "host_cpu",
        "engine_id": FIXTURE_ENGINE,
        "master_dtype": "fp32",
        "materialization_permission": "forbid",
        "provider_id": "project_owned_simd",
        "storage_dtype": "bf16",
        "target_id": "cpu",
    }
    route = route_identity()
    parameters = measurement_parameters()
    cells = [
        cell(execution, route, parameters, "fixture-train-precision-not-met", precision_not_met()),
        cell(execution, route, parameters, "fixture-train-repeatable", repeatable()),
        cell(execution, route, parameters, "fixture-train-mismatched", mismatched()),
    ]
    for entry in cells:
        entry["job_id"] = job_id
    return {
        "command": "report",
        "data": {
            "cell_reports": cells,
            "kind": "measurement_report",
            "measurement_claim": "none",
            "measurement_parameters": parameters,
            "publication_eligible": False,
            "qualification": "unqualified",
            "qualification_artifact_binding": "bytes_only_not_semantic_acceptance",
            "requested_execution": execution,
            "route_identity": route,
        },
        "errors": [],
        "schema": "kamerton.benchmark-command-envelope/v1",
        "status": "success",
    }


def measurement_parameters() -> dict[str, object]:
    return {
        "fitness": {
            "competing_accelerator_processes_max": "0",
            "cpu_busy_percent_max": "5",
            "cpu_observation_seconds": 10,
            "gpu_busy_percent_max": "5",
            "mains_required": True,
            "power_profile": "performance",
        },
        "lock_identity": "/fixture/benchmark-machine.lock",
        "measurement_basis": TRAIN_SESSION_BASIS,
        "precision": PRECISION_RULE,
        "sampling": {
            "interval_count": 9,
            "interval_schedule": [3, 3, 3],
            "stable_last": 3,
            "stable_ratio_max": "1.10",
            "starts_per_point": 3,
        },
        "session_time_budget": {
            "answer_wait_limit_seconds": 3600,
            "change": None,
            "evidence_byte_limit": 134_217_728,
            "evidence_file_limit": 4096,
            "load_compile_budget_seconds": 600,
            "min_warm_rounds": 6,
            "point_wall_time_limit_seconds": 5400,
            "scored_run_budget_seconds": 900,
            "slowdown_ratio_max": "1.10",
            "step_safety_limit_seconds": 3600,
            "target_duration_ns": 10_000_000_000,
            "train_input_byte_limit": 33_554_432,
            "train_input_file_limit": 3072,
            "warm_maximum_ns": 30_000_000_000,
            "warm_minimum_ns": 2_000_000_000,
            "warm_round_target_ns": 500_000_000,
            "warm_time_cap_seconds": 600,
        },
        "state_retention": "records_only_diagnostic_v1",
        "train_cycle_length": 1,
    }


def route_identity() -> dict[str, object]:
    source: dict[str, object] = {
        "file_format_versions": {"report": "fixture"},
        "protocol_versions": {"PROTOCOL-001": "fixture"},
        "source_commit": "0" * 40,
        "source_input_paths": ["src/fixture_engine"],
        "source_object_format": "sha1",
        "source_tree": "1" * 40,
        "spec_versions": {"MEAS-001": "fixture"},
    }
    return {
        **source,
        "build_configuration": {
            **source,
            "basis": "retained_actual_registry_build_argv",
            "commands": [["fixture-build", "--release"]],
            "instrumented_or_debug": False,
            "optimized": True,
        },
        "engine_id": FIXTURE_ENGINE,
        "executable_sha256": "2" * 64,
        "qualification_sha256": None,
    }


def repeatability(status: str) -> dict[str, object]:
    invocation = {
        "basis": "observed_worker_exchange_not_process_identity",
        "completed_monotonic_ns": 2_000_000,
        "session_id": None,
        "started_monotonic_ns": 1_000_000,
        "worker_response_sha256": "3" * 64,
    }
    matched = status == "matched"
    fingerprints = ["5" * 64] if matched else ["5" * 64, "6" * 64]
    cohort = {
        "cohort_sha256": "4" * 64,
        "execution_ids": ["fixture-execution-1", "fixture-execution-2"],
        "invocations": [invocation, invocation],
        "output_fingerprints_sha256": fingerprints,
        "request_sha256": ["7" * 64],
        "status": status,
    }
    return {
        **NOT_ASSESSED,
        "cohorts": [cohort],
        "fix_required": not matched,
        "reason": "bound_output_fingerprints_equal"
        if matched
        else "bound_output_fingerprints_differ",
        "status": status,
    }


def precision(median: str, minimum: str, maximum: str, spread: str, *, satisfied: bool) -> object:
    return {
        "all_estimates_positive": True,
        "confidence_interval_claim": "none",
        "empirical_spread_only": True,
        "maximum": maximum,
        "median": median,
        "minimum": minimum,
        "range": str(int(maximum) - int(minimum)),
        "range_over_median": spread,
        "rule": PRECISION_RULE,
        "satisfies_precision_rule": satisfied,
    }


def train_session_metadata(
    outcome: str, *, repeatability_status: str = "not_assessed"
) -> dict[str, object]:
    matched = repeatability_status == "matched"
    mismatch = repeatability_status == "mismatch"
    comparable = matched or mismatch
    digests = ["5" * 64, "5" * 64] if matched else (["5" * 64, "6" * 64] if mismatch else [])
    step_groups: list[dict[str, object]] = (
        [
            {
                "all_match": matched,
                "comparable": True,
                "completed_total_work": 1,
                "final_state_digests": digests,
                "start_count": 2,
            }
        ]
        if comparable
        else []
    )
    return {
        "calibration": None,
        "completed_ns": 2_000_000,
        "finish_growth_check": {
            "excess_ns": None,
            "finish_growth_ratio": None,
            "reference_finish_duration_ns": None,
            "reference_work_count": None,
            "scored_finish_maximum_ns": None,
            "scored_finish_median_ns": None,
            "scored_finish_minimum_ns": None,
            "scored_measured_median_ns": None,
            "scored_work_count": None,
            "status": "not_assessed",
        },
        "finish_reference": None,
        "frozen": None,
        "intervals": [],
        "limit_reason": None,
        "outcome": outcome,
        "policy": TRAIN_SESSION_POLICY,
        "repeatability_observation": {
            "all_match": matched if comparable else None,
            "comparable_start_count": 2 if comparable else 0,
            "comparison_status": repeatability_status,
            "declared_repeatable": True,
            "digest_scope": "final_state",
            "final_state_digests": digests,
            "mismatch_observed": mismatch,
            "step_groups": step_groups,
        },
        "scope_sha256": "e" * 64,
        "scored_set_started": False,
        "started_ns": 1_000_000,
        "training_inputs": {
            "batch_count": 1,
            "distinct_example_count": 1,
            "input_byte_count": 388,
        },
    }


def unavailable_external_memory() -> dict[str, object]:
    return {
        "figures_summed": False,
        "gpu_memory": None,
        "main_memory": {
            "attempt_count": 0,
            "clear_refs_reset_applied": False,
            "failure_count": 0,
            "per_session_bytes": [],
            "reason": "no_scored_sessions_observed",
            "sample_count": 0,
            "scope": "steady_step_post_warmup_vmhwm_after_clear_refs_reset",
            "status": "unknown",
            "value_bytes": None,
        },
        "measurement_origin": "external_harness_os_and_driver",
    }


def precision_not_met() -> dict[str, object]:
    return {
        "interval_estimates_ns_per_step": ["2500000000", "2800000000"],
        "precision": precision(
            "2650000000",
            "2500000000",
            "2800000000",
            "0.1132075471698113207547169811",
            satisfied=False,
        ),
        "reason": (
            "built_in_tool_smoke_only; precision_not_satisfied; training_numerics_not_verified"
        ),
        "repeatability": NOT_ASSESSED,
        "train_session": train_session_metadata("scored_unqualified"),
        "training_numerics_label": "training numerics not verified",
        "training_speed": {
            "maximum_ns": "2800000000",
            "median_ns": "2650000000",
            "minimum_ns": "2500000000",
            "status": "observed",
        },
    }


def repeatable() -> dict[str, object]:
    return {
        "interval_estimates_ns_per_step": ["245000000", "255000000"],
        "precision": precision("250000000", "245000000", "255000000", "0.04", satisfied=True),
        "reason": "built_in_tool_smoke_only; training_numerics_not_verified",
        "repeatability": repeatability("matched"),
        "train_session": train_session_metadata("scored", repeatability_status="matched"),
        "training_numerics_label": "training numerics not verified (forward/backward verified)",
        "training_speed": {
            "maximum_ns": "255000000",
            "median_ns": "250000000",
            "minimum_ns": "245000000",
            "status": "observed",
        },
    }


def mismatched() -> dict[str, object]:
    return {
        "interval_estimates_ns_per_step": [],
        "precision": None,
        "reason": (
            "warmup_stability_not_observed; repeatability_mismatched; "
            "unmeasurable_within_plan_limits"
        ),
        "repeatability": repeatability("mismatched"),
        "train_session": train_session_metadata(
            "unmeasurable_within_plan_limits", repeatability_status="mismatch"
        ),
        "training_numerics_label": "training numerics not verified",
        "training_speed": {
            "reason": "precision_or_fitness_or_complete_set_not_satisfied",
            "status": "not_measured",
        },
    }


def cell(
    execution: dict[str, object],
    route: dict[str, object],
    parameters: dict[str, object],
    cell_id: str,
    verdicts: dict[str, object],
) -> dict[str, object]:
    return {
        **verdicts,
        "baseline_usage": "built_in_tool_smoke_only",
        "campaign_id": "campaign-" + "8" * 64,
        "cell_id": cell_id,
        "comparisons": [],
        "decision_digests": {"MEAS-001": "9" * 64, "SCEN-001": "a" * 64},
        "declared_cell_ids": [cell_id],
        "engine_cpu_set": {
            "basis": "bound_execution_settings_child_affinity",
            "cpu_count": 2,
            "cpus": "0,1",
            "physical_core_count": 2,
        },
        "estimator": "external_elapsed_ns_divided_by_acknowledged_completed_steps",
        "external_memory": unavailable_external_memory(),
        "fitness": [],
        "ipc_diagnostics": [],
        "ipc_subtracted": False,
        "job_id": "job-" + cell_id,
        "load_scope": LOAD_SCOPE,
        "load_to_ready": [],
        "machine": {
            "cpu_model_names": ["Fixture CPU"],
            "gpu": None,
            "logical_cpu_count": 4,
            "physical_core_count": 2,
            "schema": "kamerton.machine-identity/v1",
            "thread_siblings": ["0,2", "1,3"],
        },
        "measured_workload_evidence_bound": False,
        "measurement_basis": TRAIN_SESSION_BASIS,
        "measurement_claim": "none",
        "measurement_parameters": parameters,
        "orchestration_status": "completed",
        "permanent_engine_property": False,
        "plan_id": "plan-" + cell_id,
        "plan_sha256": "b" * 64,
        "preparation_to_ready": [],
        "prior_accepted_route_evidence_bound": False,
        "publication_eligible": False,
        "qualification": "unqualified",
        "qualification_artifact_binding": "bytes_only_not_semantic_acceptance",
        "report_kind": "benchmark",
        "requested_execution": execution,
        "result_identity": "c" * 64,
        "route_identity": route,
        "schema": "kamerton.benchmark-measurement-report/v1",
        "scored_observations": [],
        "source_checkout": {
            "commit": "0" * 40,
            "commit_matches_bound_source": True,
        },
        "state_directory_id": "state-" + "d" * 64,
        "timing_scope": SESSION_TIMING_SCOPE,
        "training_energy": {"reason": "implementation_missing", "status": "not_measured"},
        "training_speed_scope": "warmed_ordinary_session_completed_work_diagnostic",
    }
