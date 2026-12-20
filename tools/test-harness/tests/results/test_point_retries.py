"""Unit and runner integration tests for deferred single second attempts."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.results.busy_retries import MACHINE_BUSY
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_CRASH,
    RETRY_TRIGGER_FAILED_SETUP,
    RETRY_TRIGGER_HANG_LIMIT,
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    RETRY_TRIGGER_NOT_STEADY,
    RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
    AttemptOutcome,
    classify_retry_trigger,
    run_deferred_second_attempts,
)
from kamerton_benchmark.route_runner import runner as route_runner
from kamerton_benchmark.route_runner.runner import RouteRunOptions, run_routes
from kamerton_benchmark.route_runner.summary import build_route_entry
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import runner as training_runner
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans

ROOT = Path(__file__).resolve().parents[4]
_SECOND_ATTEMPT = 2


@pytest.mark.parametrize(
    ("report", "error_code", "expected"),
    [
        pytest.param(
            {"precision": {"satisfies_precision_rule": False, "all_estimates_positive": True}},
            None,
            RETRY_TRIGGER_NOT_STEADY,
            id="not-steady",
        ),
        pytest.param(
            {"scaling_check": {"status": "below_band"}},
            None,
            RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
            id="outside-doubling-below",
        ),
        pytest.param(
            {"scaling_check": {"status": "above_band"}},
            None,
            RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND,
            id="outside-doubling-above",
        ),
        pytest.param(
            {"reason": "inference_numerics_not_verified; warmup_unsettled"},
            None,
            RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
            id="warmup-did-not-settle",
        ),
        pytest.param(
            None, MACHINE_BUSY, RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED, id="busy-error-code"
        ),
        pytest.param(
            {"reason": "inference_numerics_not_verified; fitness_cpu_busy_exceeded"},
            None,
            RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
            id="busy-fitness-reason",
        ),
        pytest.param(
            {"reason": "fitness_cpu_busy_exceeded; warmup_cut_by_time_cap"},
            None,
            None,
            id="no-retry-mixed-busy-and-warmup-cap-reason",
        ),
        pytest.param(
            {
                "reason": "fitness_cpu_busy_exceeded",
                "forward_session": {
                    "calibration": {
                        "sample": {"session_time_budget": {"warm_end": "warm_time_cap"}}
                    },
                    "intervals": [],
                },
            },
            None,
            None,
            id="no-retry-mixed-busy-and-warmup-cap-metadata",
        ),
        pytest.param(
            {
                "reason": "fitness_cpu_busy_exceeded",
                "forward_session": {
                    "outcome": "scored_outside_plan_limits",
                    "limit_reason": "scored_run_budget_seconds",
                },
            },
            None,
            None,
            id="no-retry-mixed-busy-and-partial-scored-cap",
        ),
        pytest.param(
            {
                "reason": "fitness_cpu_busy_exceeded",
                "train_session": {
                    "outcome": "unmeasurable_within_plan_limits",
                    "limit_reason": "scored_run_budget_seconds",
                },
            },
            MACHINE_BUSY,
            None,
            id="no-retry-mixed-busy-error-and-unmeasurable-scored-cap",
        ),
        pytest.param(
            {
                "reason": "training_numerics_not_verified; warmup_cut_by_time_cap",
                "precision": {"satisfies_precision_rule": False, "all_estimates_positive": True},
            },
            None,
            None,
            id="no-retry-warmup-cut-by-cap",
        ),
        pytest.param(
            {
                "forward_session": {"outcome": "scored_outside_plan_limits"},
                "scaling_check": {"status": "below_band"},
            },
            None,
            None,
            id="no-retry-partial-time-limit",
        ),
        pytest.param(
            {"train_session": {"outcome": "unmeasurable_within_plan_limits"}},
            None,
            None,
            id="no-retry-unmeasurable-limit",
        ),
        pytest.param(
            {"reason": "training_numerics_not_verified; declared_repeatability_mismatch"},
            None,
            None,
            id="no-retry-repeatability-mismatch",
        ),
        pytest.param(
            {"precision": {"satisfies_precision_rule": True, "all_estimates_positive": True}},
            None,
            None,
            id="no-retry-steady",
        ),
        pytest.param(None, "BENCH_WORKER_CRASH", RETRY_TRIGGER_CRASH, id="retry-worker-crash"),
        pytest.param(None, "BENCH_WORKER_EXIT", RETRY_TRIGGER_CRASH, id="retry-worker-exit"),
        pytest.param(
            None, "BENCH_SESSION_ENGINE_EXIT", None, id="no-retry-session-exit-without-status"
        ),
        pytest.param(None, "BENCH_SESSION_EOF", None, id="no-retry-session-eof-without-status"),
        pytest.param(
            None, "BENCH_ENGINE_LAUNCH", RETRY_TRIGGER_FAILED_SETUP, id="retry-failed-launch"
        ),
        pytest.param(
            None, "BENCH_ENGINE_BUILD", RETRY_TRIGGER_FAILED_SETUP, id="retry-failed-build"
        ),
        pytest.param(
            None, "BENCH_SESSION_OPEN", RETRY_TRIGGER_FAILED_SETUP, id="retry-failed-open"
        ),
        pytest.param(
            None, "BENCH_COMPILE_CACHE", RETRY_TRIGGER_FAILED_SETUP, id="retry-failed-cache"
        ),
        pytest.param(None, "BENCH_SESSION_TIMEOUT", RETRY_TRIGGER_HANG_LIMIT, id="retry-cmd-hang"),
        pytest.param(
            None, "BENCH_ENGINE_TIMEOUT", RETRY_TRIGGER_HANG_LIMIT, id="retry-engine-hang"
        ),
        pytest.param(
            {
                "train_session": {
                    "outcome": "scored_outside_plan_limits",
                    "limit_reason": "step_safety_limit",
                },
                "reason": "scored_outside_plan_limits; limit_step_safety_limit",
            },
            None,
            RETRY_TRIGGER_HANG_LIMIT,
            id="retry-step-safety-partial",
        ),
        pytest.param(
            {
                "train_session": {
                    "outcome": "unmeasurable_within_plan_limits",
                    "limit_reason": "step_safety_limit",
                },
                "reason": "unmeasurable_within_plan_limits; stopped at the step safety limit",
            },
            None,
            RETRY_TRIGGER_HANG_LIMIT,
            id="retry-step-safety-unmeasurable",
        ),
        pytest.param(
            {
                "train_session": {
                    "outcome": "scored_unqualified",
                    "limit_reason": None,
                    "calibration": {"sample": {"session_time_budget": {"warm_end": "stable"}}},
                    "intervals": [
                        {"sample": {"session_time_budget": {"warm_end": "warm_time_cap"}}}
                    ],
                },
                "precision": {"satisfies_precision_rule": False, "all_estimates_positive": True},
            },
            None,
            None,
            id="no-retry-complete-9-of-9-with-scored-warmup-cap",
        ),
        pytest.param(
            {
                "train_session": {
                    "outcome": "scored_outside_plan_limits",
                    "limit_reason": "point_wall_time_limit_seconds",
                },
            },
            "BENCH_SESSION_TIMEOUT",
            None,
            id="no-retry-point-wall-limit-never-hang",
        ),
        pytest.param(
            None, "BENCH_POINT_WALL_LIMIT", None, id="no-retry-point-wall-limit-error-code"
        ),
        pytest.param(
            {"scaling_check": {"status": "below_band"}},
            "BENCH_REFERENCE_CHECK",
            None,
            id="no-retry-wrong-answer-reference-check",
        ),
        pytest.param(
            None, "BENCH_REFERENCE_ANSWER", None, id="no-retry-wrong-answer-reference-answer"
        ),
        pytest.param(
            {
                "precision": {"satisfies_precision_rule": False, "all_estimates_positive": True},
                "reference_check": {"outcome": "failed"},
            },
            None,
            None,
            id="no-retry-wrong-answer-report-check",
        ),
        pytest.param(
            None, "BENCH_DESCENDANT_CLEANUP", None, id="no-retry-descendant-cleanup-failure"
        ),
        pytest.param(None, "BENCH_ENGINE_OUT_OF_MEMORY", None, id="no-retry-oom"),
        pytest.param(None, "BENCH_ENGINE_UNSUPPORTED", None, id="no-retry-unsupported"),
    ],
)
def test_should_classify_only_eligible_retry_triggers_when_evaluating_first_attempt(
    report: JsonObject | None, error_code: str | None, expected: str | None
) -> None:
    # Given: a first-attempt report and optional error code covering every outcome class.
    # When: classifying whether the point qualifies for a deferred second attempt.
    trigger = classify_retry_trigger(report, error_code=error_code)
    # Then: eligible triggers retry; time limits, warm-up caps, and wrong answers never retry.
    assert trigger == expected


def test_should_defer_retries_until_after_pass_one_and_keep_worse_second_result_when_running() -> (
    None
):
    # Given: four points (steady, outside-band getting worse on pass 2, time-capped, unsteady).
    order: list[tuple[str, int]] = []

    def execute(item: str, attempt: int) -> AttemptOutcome[str]:
        order.append((item, attempt))
        if item == "steady":
            return AttemptOutcome("steady-1", {"precision": {"satisfies_precision_rule": True}})
        if item == "doubling":
            if attempt == 1:
                return AttemptOutcome(
                    "doubling-1-fast", {"scaling_check": {"status": "below_band"}}
                )
            return AttemptOutcome(
                "doubling-2-worse-unsteady",
                {"precision": {"satisfies_precision_rule": False, "all_estimates_positive": True}},
            )
        if item == "capped":
            return AttemptOutcome("capped-1", {"reason": "warmup_cut_by_time_cap"})
        if attempt == 1:
            return AttemptOutcome(
                "unsteady-1",
                {"precision": {"satisfies_precision_rule": False, "all_estimates_positive": True}},
            )
        return AttemptOutcome(
            "unsteady-2-still-unsteady",
            {"precision": {"satisfies_precision_rule": False, "all_estimates_positive": True}},
        )

    # When: running deferred second attempts over all four points.
    resolutions = run_deferred_second_attempts(
        ["steady", "doubling", "capped", "unsteady"], execute
    )
    # Then: every pass-1 attempt finishes before pass 2, max 1 retry runs, and pass 2 is final.
    assert order == [
        ("steady", 1),
        ("doubling", 1),
        ("capped", 1),
        ("unsteady", 1),
        ("doubling", 2),
        ("unsteady", 2),
    ]
    assert resolutions[0].attempt_number == 1 and resolutions[0].prior_attempt is None
    assert resolutions[1].attempt_number == _SECOND_ATTEMPT
    assert resolutions[1].retry_trigger == RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND
    assert resolutions[1].final.payload == "doubling-2-worse-unsteady"
    assert resolutions[1].prior_attempt is not None
    assert resolutions[1].prior_attempt.payload == "doubling-1-fast"
    assert resolutions[2].attempt_number == 1 and resolutions[2].prior_attempt is None
    assert resolutions[3].attempt_number == _SECOND_ATTEMPT
    assert resolutions[3].retry_trigger == RETRY_TRIGGER_NOT_STEADY
    assert resolutions[3].final.payload == "unsteady-2-still-unsteady"


def test_should_run_deferred_route_retry_after_pass_one_and_validate_schema_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two selected routes where the first is outside the doubling band and the second steady.
    store = FileStore(tmp_path / "state")
    calls: list[tuple[str, str | None]] = []

    def fake_run_one(
        target: route_runner._RouteRunTarget,
        plan: route_runner._RoutePlan,
        options: RouteRunOptions,
    ) -> JsonObject:
        _ = options
        calls.append((plan.descriptor.route_id, target.state_name))
        name = target.state_name or plan.descriptor.route_id
        bundle_dir = target.parent_store.root / name / "bundle"
        bundle_dir.mkdir(parents=True)
        report: JsonObject = (
            {"scaling_check": {"status": "below_band"}}
            if target.state_name is None and plan.descriptor.route_id == calls[0][0]
            else {"precision": {"satisfies_precision_rule": True, "all_estimates_positive": True}}
        )
        (bundle_dir / "report.json").write_bytes(canonical_json_bytes(report))
        median = "500" if target.state_name is None else "900"
        resolved_store = target.parent_store.root.resolve(strict=True)
        return build_route_entry(
            plan,
            status="succeeded",
            state_directory=(resolved_store / name).relative_to(target.root).as_posix(),
            tuning_fill_status="not_applicable",
            details={
                "result_bundle": (resolved_store / name / "bundle")
                .relative_to(target.root)
                .as_posix(),
                "median_ns": median,
            },
        )

    selected_plans = route_runner.select_routes(
        ROOT, route_selectors=("rust-educational", "dotnet-educational")
    )
    monkeypatch.setattr(route_runner, "_run_one_route", fake_run_one)
    monkeypatch.setattr(
        route_runner,
        "select_routes",
        lambda _root, **_kwargs: selected_plans,
    )
    # When: running run_routes with deferred_retries=True.
    try:
        summary = run_routes(
            tmp_path,
            store,
            RouteRunOptions(
                lock_path=tmp_path / "machine.lock",
                deferred_retries=True,
                run_reference_check=False,
            ),
        )
    finally:
        store.close()
    # Then: pass 1 finishes both routes before retry runs, attempt 2 is final, and schema validates.
    assert [state for _route, state in calls] == [None, None, f"{calls[0][0]}-attempt-2"]
    routes = [require_object(item, "route") for item in require_array(summary["routes"], "routes")]
    assert routes[0]["attempt_number"] == _SECOND_ATTEMPT
    assert routes[0]["retry_trigger"] == RETRY_TRIGGER_OUTSIDE_DOUBLING_BAND
    assert routes[0]["median_ns"] == "900"
    prior = require_object(routes[0]["prior_attempt"], "prior_attempt")
    assert prior["attempt_number"] == 1 and prior["median_ns"] == "500"
    assert "attempt_number" not in routes[1]
    envelope: JsonObject = {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "run-routes",
        "status": "success",
        "errors": [],
        "data": summary,
    }
    validate_public_document(ROOT, "command-envelope.schema.json", envelope)


def _setup_two_point_training_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    return _setup_training_index_points(tmp_path, monkeypatch, 2)


def test_should_run_deferred_training_retry_after_all_pass_one_points_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a training plans index with two admitted points where point 1 fails busy on pass 1.
    store = FileStore(tmp_path / "train-state")
    index_path = _setup_two_point_training_index(tmp_path, monkeypatch)
    executed: list[str] = []

    def fake_execute(
        _root: Path, active_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        _ = retry_when_busy
        executed.append(plan_path.name)
        if plan_path.name == "p1.json" and executed.count("p1.json") == 1:
            raise BenchmarkError(MACHINE_BUSY, "cpu_busy_exceeded")
        bundle_rel = f"results/bundle-{len(executed)}"
        bundle_dir = active_store.root / bundle_rel
        bundle_dir.mkdir(parents=True)
        (bundle_dir / "report.json").write_bytes(
            canonical_json_bytes(
                {
                    "train_session": {"outcome": "scored", "limit_reason": None},
                    "precision": {"satisfies_precision_rule": True, "all_estimates_positive": True},
                }
            )
        )
        return {"result_bundles": [bundle_rel]}

    monkeypatch.setattr(training_runner, "execute_plan_in_store", fake_execute)
    # When: running run_training_plans with deferred_retries=True.
    try:
        summary = run_training_plans(
            tmp_path,
            store,
            index_path,
            TrainingRunOptions(
                routes=(),
                retry_when_busy=False,
                dry_run=False,
                output_path=None,
                deferred_retries=True,
            ),
        )
    finally:
        store.close()
    # Then: pass 1 executes pt1 and pt2 before retrying pt1 once, linked to prior busy attempt.
    assert executed == ["p1.json", "p2.json", "p1.json"]
    route = require_object(require_array(summary["routes"], "routes")[0], "route")
    points = [require_object(item, "pt") for item in require_array(route["points"], "points")]
    assert points[0]["attempt_number"] == _SECOND_ATTEMPT
    assert points[0]["retry_trigger"] == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    assert points[0]["status"] == "completed"
    prior = require_object(points[0]["prior_attempt"], "prior")
    assert prior["attempt_number"] == 1 and prior["error_code"] == MACHINE_BUSY
    assert "attempt_number" not in points[1]
    envelope: JsonObject = {
        "schema": "kamerton.benchmark-command-envelope/v1",
        "command": "run-training-plans",
        "status": "success",
        "errors": [],
        "data": summary,
    }
    validate_public_document(ROOT, "command-envelope.schema.json", envelope)


def _setup_training_index_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, count: int
) -> Path:
    plans_dir = tmp_path / "plans"
    plans_dir.mkdir(exist_ok=True)
    for idx in range(1, count + 1):
        (plans_dir / f"p{idx}.json").write_text("{}", encoding="utf-8")
    (plans_dir / "training-plans.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        training_runner,
        "load_training_plans_index",
        lambda _p: (
            {},
            [{"point_id": f"pt{idx}"} for idx in range(1, count + 1)],
            {
                "rust-educational": {
                    "points": [
                        {
                            "point_id": f"pt{idx}",
                            "status": "admitted",
                            "plan": {"path": f"plans/p{idx}.json"},
                        }
                        for idx in range(1, count + 1)
                    ]
                }
            },
        ),
    )
    monkeypatch.setattr(
        training_runner,
        "indexed_plan_hashes",
        lambda _r, _p: {
            f"rust-educational-training-pt{idx}": str(idx) * 64 for idx in range(1, count + 1)
        },
    )
    monkeypatch.setattr(training_runner, "ordered_training_profiles", lambda profiles: profiles)
    return plans_dir / "training-plans.json"
