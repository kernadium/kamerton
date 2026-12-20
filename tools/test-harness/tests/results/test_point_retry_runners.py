"""Runner retry-trigger tests for crashes, setup failures, hang limits, and public causes."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.publication.public_rows.export import (
    PublicResultValues,
    public_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_CRASH,
    RETRY_TRIGGER_FAILED_SETUP,
    RETRY_TRIGGER_HANG_LIMIT,
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
    AttemptOutcome,
    run_deferred_second_attempts,
)
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.route_runner.summary import build_route_entry
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import runner as training_runner
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans

from results.test_point_retries import ROOT, _setup_training_index_points

_EXIT_SIGKILL = -9


def _minimal_train_budget_params() -> JsonObject:
    return {
        "measurement_basis": "ordinary_train_session_completed_work_v1",
        "sampling": {
            "interval_count": 9,
            "starts_per_point": 3,
            "interval_schedule": [3, 3, 3],
            "stable_last": 3,
            "stable_ratio_max": "1.10",
        },
        "fitness": {"mains_required": True, "gpu_busy_percent_max": "5"},
        "lock_identity": "synthetic-lock",
        "precision": {
            "metric": "observed_range_over_median",
            "maximum_ratio": "0.10",
            "positive_estimates_required": True,
        },
        "train_cycle_length": 2,
        "session_time_budget": {
            "scored_run_budget_seconds": 900,
            "point_wall_time_limit_seconds": 5400,
            "warm_round_target_ns": 500_000_000,
            "warm_minimum_ns": 2_000_000_000,
            "warm_maximum_ns": 30_000_000_000,
            "min_warm_rounds": 6,
            "warm_time_cap_seconds": 600,
            "target_duration_ns": 10_000_000_000,
            "load_compile_budget_seconds": 600,
            "slowdown_ratio_max": "1.10",
            "train_input_byte_limit": 33_554_432,
            "train_input_file_limit": 3072,
            "step_safety_limit_seconds": 3600,
            "answer_wait_limit_seconds": 3600,
            "evidence_byte_limit": 134_217_728,
            "evidence_file_limit": 4096,
            "change": None,
        },
        "state_retention": "records_only_diagnostic_v1",
    }


def _install_three_route_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[tuple[route_runner._RoutePlan, ...], list[tuple[str, str | None]]]:
    calls: list[tuple[str, str | None]] = []
    selected_plans = route_runner.select_routes(
        ROOT, route_selectors=("rust-educational", "dotnet-educational", "dotnet-optimized")
    )
    first_failures: dict[str, tuple[str, str, JsonObject | None]] = {
        selected_plans[0].descriptor.route_id: (
            "BENCH_WORKER_EXIT",
            "engine exited with signal 11",
            None,
        ),
        selected_plans[1].descriptor.route_id: (
            "BENCH_ENGINE_LAUNCH",
            "launch binary failed setup",
            None,
        ),
        selected_plans[2].descriptor.route_id: (
            "BENCH_REFERENCE_CHECK",
            "forward output exceeded tolerance",
            {
                "outcome": "outside_tolerance",
                "reason": "forward output exceeded tolerance",
                "compared_value_count": 100,
                "retained": True,
            },
        ),
    }

    def fake_run_one(
        target: route_runner._RouteRunTarget,
        plan: route_runner._RoutePlan,
        options: RouteRunOptions,
    ) -> JsonObject:
        _ = options
        rid = plan.descriptor.route_id
        calls.append((rid, target.state_name))
        name = target.state_name or rid
        resolved_store = target.parent_store.root.resolve(strict=True)
        state_rel = (resolved_store / name).relative_to(target.root).as_posix()
        if target.state_name is None:
            code, msg, ref_check = first_failures[rid]
            details: JsonObject = {"error_code": code, "error_message": msg}
            if ref_check is not None:
                details["reference_check"] = ref_check
            return build_route_entry(
                plan,
                status="failed",
                state_directory=state_rel,
                tuning_fill_status="not_applicable",
                details=details,
            )
        return build_route_entry(
            plan,
            status="succeeded",
            state_directory=state_rel,
            tuning_fill_status="not_applicable",
            details={"median_ns": "750"},
        )

    monkeypatch.setattr(route_runner, "_run_one_route", fake_run_one)
    monkeypatch.setattr(route_runner, "select_routes", lambda _root, **_kw: selected_plans)
    return selected_plans, calls


def test_should_retry_crash_and_setup_only_when_route_runner_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: three forward routes: crash, failed setup, and wrong answer on pass 1.
    store = FileStore(tmp_path / "fwd-fail-state")
    selected_plans, calls = _install_three_route_failures(monkeypatch)
    # When: running routes with default deferred retries enabled.
    try:
        with pytest.raises(BenchmarkError, match="1 of 3 routes failed"):
            run_routes(
                tmp_path,
                store,
                RouteRunOptions(lock_path=tmp_path / "machine.lock", run_reference_check=False),
            )
        summary_doc = require_object(
            load_json(store.root / "routes-summary.json", "summary"), "summary"
        )
    finally:
        store.close()
    # Then: crash and failed-setup retry with cause preserved; wrong answer never retries.
    assert [state for _rid, state in calls] == [
        None,
        None,
        None,
        f"{selected_plans[0].descriptor.route_id}-attempt-2",
        f"{selected_plans[1].descriptor.route_id}-attempt-2",
    ]
    routes = [
        require_object(item, "route") for item in require_array(summary_doc["routes"], "routes")
    ]
    assert routes[0]["retry_trigger"] == RETRY_TRIGGER_CRASH
    assert require_object(routes[0]["prior_attempt"], "p")["error_message"] == (
        "engine exited with signal 11"
    )
    assert routes[1]["retry_trigger"] == RETRY_TRIGGER_FAILED_SETUP
    assert require_object(routes[1]["prior_attempt"], "p")["error_message"] == (
        "launch binary failed setup"
    )
    assert "attempt_number" not in routes[2] and routes[2]["error_code"] == "BENCH_REFERENCE_CHECK"
    validate_public_document(
        ROOT,
        "command-envelope.schema.json",
        {
            "schema": "kamerton.benchmark-command-envelope/v1",
            "command": "run-routes",
            "status": "success",
            "errors": [],
            "data": summary_doc,
        },
    )


def _install_four_point_training_failures(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    executed: list[str] = []
    pass_one_reports: dict[str, JsonObject] = {
        "p1.json": {
            "train_session": {
                "outcome": "unmeasurable_within_plan_limits",
                "limit_reason": "step_safety_limit",
            },
            "reason": "unmeasurable_within_plan_limits; stopped at the step safety limit",
        },
        "p3.json": {
            "measurement_parameters": _minimal_train_budget_params(),
            "train_session": {
                "outcome": "scored_outside_plan_limits",
                "limit_reason": "point_wall_time_limit_seconds",
            },
            "reason": "scored_outside_plan_limits; limit_point_wall_time_limit_seconds",
        },
        "p4.json": {
            "train_session": {
                "outcome": "scored_unqualified",
                "limit_reason": None,
                "calibration": {"sample": {"session_time_budget": {"warm_end": "stable"}}},
                "intervals": [{"sample": {"session_time_budget": {"warm_end": "warm_time_cap"}}}],
            },
            "reason": "scored_unqualified; warmup_cut_by_time_cap",
        },
    }

    def fake_execute(
        _root: Path, active_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        _ = retry_when_busy
        executed.append(plan_path.name)
        attempt_no = executed.count(plan_path.name)
        if plan_path.name == "p2.json" and attempt_no == 1:
            raise BenchmarkError(
                "BENCH_SESSION_EOF", "worker pipe closed unexpectedly", exit_status=_EXIT_SIGKILL
            )
        bundle_rel = f"results/bundle-{len(executed)}"
        bundle_dir = active_store.root / bundle_rel
        bundle_dir.mkdir(parents=True)
        report: JsonObject = (
            pass_one_reports[plan_path.name]
            if attempt_no == 1 and plan_path.name in pass_one_reports
            else {
                "train_session": {"outcome": "scored", "limit_reason": None},
                "precision": {"satisfies_precision_rule": True, "all_estimates_positive": True},
            }
        )
        (bundle_dir / "report.json").write_bytes(canonical_json_bytes(report))
        return {"result_bundles": [bundle_rel]}

    monkeypatch.setattr(training_runner, "execute_plan_in_store", fake_execute)
    return executed


def test_should_retry_hang_and_crash_only_when_training_runner_executes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: four training points: step-safety hang, crash, point wall limit, and warmup cap.
    store = FileStore(tmp_path / "train-fail-state")
    index_path = _setup_training_index_points(tmp_path, monkeypatch, 4)
    executed = _install_four_point_training_failures(monkeypatch)
    # When: running all four points with default deferred retries enabled.
    try:
        summary = run_training_plans(
            tmp_path,
            store,
            index_path,
            TrainingRunOptions(routes=(), retry_when_busy=False, dry_run=False, output_path=None),
        )
    finally:
        store.close()
    # Then: only step-safety hang and crash retry at the end; point-wall and warmup-cap never retry.
    assert executed == ["p1.json", "p2.json", "p3.json", "p4.json", "p1.json", "p2.json"]
    route = require_object(require_array(summary["routes"], "routes")[0], "route")
    points = [require_object(item, "pt") for item in require_array(route["points"], "points")]
    assert points[0]["retry_trigger"] == RETRY_TRIGGER_HANG_LIMIT
    assert require_object(points[0]["prior_attempt"], "p")["status"] == (
        "stopped_at_step_safety_limit"
    )
    assert points[1]["retry_trigger"] == RETRY_TRIGGER_CRASH
    assert require_object(points[1]["prior_attempt"], "p")["error_code"] == "BENCH_SESSION_EOF"
    assert "attempt_number" not in points[2] and "attempt_number" not in points[3]
    validate_public_document(
        ROOT,
        "command-envelope.schema.json",
        {
            "schema": "kamerton.benchmark-command-envelope/v1",
            "command": "run-training-plans",
            "status": "success",
            "errors": [],
            "data": summary,
        },
    )


def test_should_validate_prior_attempt_triggers_when_exporting_public_rows() -> None:
    # Given: the repository version and valid or unknown prior_attempt retry triggers.
    version = (ROOT / "VERSION").read_text(encoding="ascii").strip()
    # When: building public forward and training result rows with prior_attempt causes.
    fwd_row = public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id="diagnostic_network_2_batch1_existing_2a_streams",
            route_plan_id="rust-educational-forward-session",
            operation="forward",
            median="1000000",
            spread_range_over_median="0.02",
            repeat_count=9,
            output_check=forward_output_check(
                outcome="not_checked",
                reason_code="no_reference_check_recorded",
                tolerance_status=None,
            ),
            prior_attempt={
                "retry_trigger": RETRY_TRIGGER_CRASH,
                "cause": "engine exited signal 11",
            },
        ),
        root=ROOT,
    )
    trn_row = public_result_row(
        PublicResultValues(
            kamerton_version=version,
            profile_id="network_2_batch16384_adamw32",
            route_plan_id="rust-educational-forward-session",
            operation="ordinary_train_session_completed_work_v1",
            median="2000000",
            spread_range_over_median="0.03",
            repeat_count=9,
            unit="ns/training-step",
            output_check=training_output_check(),
            prior_attempt={
                "retry_trigger": RETRY_TRIGGER_HANG_LIMIT,
                "cause": "stopped at the step safety limit",
            },
        ),
        root=ROOT,
    )
    # Then: valid triggers validate cleanly while an unknown trigger fails closed.
    assert require_object(fwd_row["prior_attempt"], "p")["retry_trigger"] == RETRY_TRIGGER_CRASH
    assert require_object(trn_row["prior_attempt"], "p")["retry_trigger"] == (
        RETRY_TRIGGER_HANG_LIMIT
    )
    with pytest.raises(BenchmarkError, match="unknown prior_attempt retry_trigger"):
        public_result_row(
            PublicResultValues(
                kamerton_version=version,
                profile_id="diagnostic_network_2_batch1_existing_2a_streams",
                route_plan_id="rust-educational-forward-session",
                operation="forward",
                median="1000000",
                spread_range_over_median="0.02",
                repeat_count=9,
                output_check=forward_output_check(
                    outcome="not_checked",
                    reason_code="no_reference_check_recorded",
                    tolerance_status=None,
                ),
                prior_attempt={"retry_trigger": "wrong_answer", "cause": "forbidden"},
            ),
            root=ROOT,
        )


@pytest.mark.parametrize(
    ("reason", "expected_attempts", "expected_trigger"),
    [
        pytest.param(
            "inference_numerics_not_verified; warmup_unsettled",
            [1, 2],
            RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
            id="positive-warmup-unsettled",
        ),
        pytest.param(
            "inference_numerics_not_verified; fitness_battery",
            [1, 2],
            RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
            id="positive-fitness-battery",
        ),
        pytest.param(
            "inference_numerics_not_verified; untimed_memory_run_failed",
            [1],
            None,
            id="negative-memory-run-only",
        ),
        pytest.param(
            "inference_numerics_not_verified; untimed_memory_run_failed; warmup_unsettled",
            [1],
            None,
            id="mixture-memory-run-and-warmup",
        ),
        pytest.param(
            "inference_numerics_not_verified; untimed_memory_run_failed; fitness_battery",
            [1],
            None,
            id="mixture-memory-run-and-battery",
        ),
        pytest.param(
            "inference_numerics_not_verified; untimed_memory_run_failed; limit_later_start_crashed",
            [1],
            None,
            id="mixture-memory-run-and-later-crash",
        ),
        pytest.param(
            "inference_numerics_not_verified; fitness_lock_identity_changed; warmup_unsettled",
            [1],
            None,
            id="mixture-lock-changed-and-warmup",
        ),
        pytest.param(
            "inference_numerics_not_verified; fitness_gpu_device_changed; warmup_unsettled",
            [1],
            None,
            id="mixture-gpu-device-changed-and-warmup",
        ),
        pytest.param(
            "inference_numerics_not_verified; fitness_lock_identity_invalid; "
            "fitness_cpu_busy_exceeded; warmup_unsettled",
            [1],
            None,
            id="mixture-lock-invalid-cpu-busy-and-warmup",
        ),
        pytest.param(
            "inference_numerics_not_verified; fitness_gpu_applicability_changed; "
            "limit_later_start_crashed",
            [1],
            None,
            id="mixture-gpu-applicability-and-later-crash",
        ),
    ],
)
def test_should_veto_second_attempt_when_no_retry_rule_coexists_with_eligible_trigger(
    reason: str,
    expected_attempts: list[int],
    expected_trigger: str | None,
) -> None:
    # Given: a deferred second-attempt runner recording every executed attempt number.
    executed: list[int] = []

    def execute_attempt(point: str, attempt_number: int) -> AttemptOutcome[str]:
        executed.append(attempt_number)
        return AttemptOutcome(payload=f"{point}-{attempt_number}", report={"reason": reason})

    # When: running run_deferred_second_attempts over the single point outcome.
    resolutions = run_deferred_second_attempts(["point-a"], execute_attempt)
    resolution = resolutions[0]

    # Then: eligible controls run attempts [1, 2]; any memory-run or integrity veto caps at [1].
    assert executed == expected_attempts
    assert resolution.attempt_number == len(expected_attempts)
    assert resolution.retry_trigger == expected_trigger
