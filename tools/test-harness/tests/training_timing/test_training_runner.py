"""Faked-executor multi-point route runner tests: order, 2nd-stop termination, and reruns."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

import pytest
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.busy_retries import MACHINE_BUSY
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore
from kamerton_benchmark.training_timing import plan_identity
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.training_plan_support import (
    OUTPUT,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
    route_points,
    scored_train_session_report,
    stopped_train_session_metadata,
    training_checkout,
)

ROUTE_A = "dotnet-educational"
ROUTE_B = "dotnet-optimized"
EXPECTED_STEP_LIMIT_REASON = "stopped at the step safety limit"
EXPECTED_ROUTE_STOP_REASON = "not run: the route ended after a second stop at the step safety limit"
EXPECTED_UNMEASURABLE = "unmeasurable_within_plan_limits"
ORDERED_FOUR_POINTS = (
    "network_1_batch1_adamw32",
    "network_1_batch1_hybrid_blockwise_adamw8bit",
    "network_1_batch64_adamw32",
    "network_1_batch64_hybrid_blockwise_adamw8bit",
)
_FULL_ESTIMATES: list[JsonValue] = [
    "1000",
    "1010",
    "1020",
    "1030",
    "1040",
    "1050",
    "1060",
    "1070",
]
_PARTIAL_ESTIMATES: list[JsonValue] = ["1000", "1020"]
_EXPECTED_STOPPED_COUNT = 3
_EXPECTED_SKIPPED_COUNT = 2
_STEP_SAFETY_LIMIT_SECONDS = 3600


def four_point_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create a synthetic training checkout with batch 1/64 profiles and MEAS step safety limit."""
    root = training_checkout(tmp_path, monkeypatch)
    meas_doc = json.loads((root / "spec/decisions/MEAS-001.json").read_bytes())
    assert (
        meas_doc["normative_value"]["ordinary_train_session_completed_work"][
            "selected_time_budget"
        ]["step_safety_limit_seconds"]
        == _STEP_SAFETY_LIMIT_SECONDS
    )
    shutil.copy2(
        REPOSITORY_ROOT / "benchmarks/profiles/network-1-batch64.json",
        root / "benchmarks/profiles/network-1-batch64.json",
    )
    for variant, slug in (
        ("adamw32", "adamw32"),
        ("hybrid_blockwise_adamw8bit", "hybrid-blockwise-adamw8bit"),
    ):
        base_path = root / f"benchmarks/profiles/training-network-1-batch1-{slug}.json"
        doc = json.loads(base_path.read_bytes())
        doc["network_profile"] = "benchmarks/profiles/network-1-batch64.json"
        doc["optimizer_configuration"]["optimizer_variant"] = variant
        target = root / f"benchmarks/profiles/training-network-1-batch64-{slug}.json"
        target.write_text(json.dumps(doc), encoding="utf-8")
    return root


def _report_for_outcome(*, plan_id: str, job_id: str, mode: str) -> JsonObject:
    if mode == "scored":
        return {
            **scored_train_session_report(
                estimates=_FULL_ESTIMATES, frozen={"W": 4, "R_warm": 5, "N": 8, "L": 28}
            ),
            "job_id": job_id,
            "plan_id": plan_id,
        }
    if mode == "step_limit_partial":
        report = scored_train_session_report(
            estimates=_PARTIAL_ESTIMATES, frozen={"W": 1, "R_warm": 1, "N": 1, "L": 2}
        )
        ts = require_object(report["train_session"], "train_session")
        ts["outcome"] = "scored_outside_plan_limits"
        ts["limit_reason"] = "step_safety_limit"
        report["precision"] = None
        report["training_speed"] = {
            "status": "observed",
            "median_ns": "1010",
            "minimum_ns": "1000",
            "maximum_ns": "1020",
        }
        report["reason"] = f"scored_outside_plan_limits; {EXPECTED_STEP_LIMIT_REASON}"
        return {**report, "job_id": job_id, "plan_id": plan_id}
    if mode == "step_limit_zero":
        ts = stopped_train_session_metadata()
        ts["limit_reason"] = "step_safety_limit"
        return {
            **scored_train_session_report(
                estimates=[], frozen={"W": 1, "R_warm": 1, "N": 1, "L": 2}
            ),
            "precision": None,
            "interval_estimates_ns_per_step": [],
            "train_session": ts,
            "reason": f"{EXPECTED_UNMEASURABLE}; {EXPECTED_STEP_LIMIT_REASON}",
            "job_id": job_id,
            "plan_id": plan_id,
        }
    raise AssertionError(f"unexpected synthetic mode {mode!r}")


def install_fake_executor(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: dict[str, str],
    launched: list[str],
) -> Callable[[Path, FileStore, Path], JsonObject]:
    calls = 0

    def fake_execute(
        root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        nonlocal calls
        calls += 1
        assert retry_when_busy is False
        plan = load_plan(root, plan_path)
        launched.append(plan.plan_id)
        rev = int(str(route_store.load_queue()["revision"]))
        added, _ = route_store.add_job(
            plan, expected_revision=rev, client_request_id=f"add-{calls}"
        )
        job_id = str(added["job_id"])
        attempt = route_store.begin_attempt(
            job_id,
            expected_revision=rev + 1,
            client_request_id=f"run-{calls}",
            retry_abandoned=False,
        )
        route_store.write_attempt(
            attempt,
            {
                "schema": ATTEMPT_SCHEMA,
                "attempt_id": attempt,
                "job_id": job_id,
                "status": "succeeded",
            },
        )
        bundle_rel = Path("results") / job_id / plan.plan_id / f"result-{calls}"
        bundle = route_store.create_directory(bundle_rel)
        route_store.create_once_json(
            bundle / "report.json",
            _report_for_outcome(plan_id=plan.plan_id, job_id=job_id, mode=outcomes[plan.plan_id]),
        )
        return {
            "attempt_id": attempt,
            "job_id": job_id,
            "result_bundles": [bundle_rel.as_posix()],
        }

    monkeypatch.setattr(
        "kamerton_benchmark.training_timing.runner.execute_plan_in_store", fake_execute
    )
    return fake_execute


def _rows_by_key(report: JsonObject) -> dict[tuple[str, str], JsonObject]:
    return {
        (str(require_object(row, "r")["route_id"]), str(require_object(row, "r")["point_id"])): (
            require_object(row, "r")
        )
        for row in require_array(report["rows"], "rows")
    }


def _assert_stopped_report_rows(report: JsonObject) -> None:
    rows = _rows_by_key(report)
    a0 = rows[ROUTE_A, ORDERED_FOUR_POINTS[0]]
    assert a0["status"] == "measured" and a0["reason"] is None
    a0_times = require_object(a0["step_times"], "a0 times")
    assert a0_times["outcome"] == "scored_outside_plan_limits"
    assert EXPECTED_STEP_LIMIT_REASON in str(a0_times["qualification_reason"])

    a1 = rows[ROUTE_A, ORDERED_FOUR_POINTS[1]]
    assert (a1["status"], a1["reason"]) == ("no_estimate", EXPECTED_STEP_LIMIT_REASON)
    assert require_object(a1["step_times"], "a1 times")["outcome"] == EXPECTED_UNMEASURABLE

    for skipped_point in ORDERED_FOUR_POINTS[2:]:
        row = rows[ROUTE_A, skipped_point]
        assert (row["status"], row["outcome"], row["reason"]) == (
            "no_result",
            EXPECTED_UNMEASURABLE,
            EXPECTED_ROUTE_STOP_REASON,
        )
        assert "step_times" not in row

    assert rows[ROUTE_B, ORDERED_FOUR_POINTS[0]]["status"] == "measured"
    for completed_point in ORDERED_FOUR_POINTS[1:]:
        row = rows[ROUTE_B, completed_point]
        assert row["status"] == "measured"
        assert require_object(row["step_times"], "b times")["outcome"] == "scored"


def test_should_stop_route_after_second_step_safety_stop_when_running_multi_point_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a 4-point grid across two routes where route A hits 2 stops and route B completes all 4
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root))
    plans_path = root / OUTPUT / "training-plans.json"
    outcomes = {
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]): "step_limit_zero",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[3]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[1]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[3]): "scored",
    }
    launched: list[str] = []
    install_fake_executor(monkeypatch, outcomes, launched)
    base_args = [
        "run-training-plans",
        "--repository-root",
        str(root),
        "--state-root",
        str(root / STATE),
        "--plans",
        str(plans_path),
        "--route",
        ROUTE_A,
        "--route",
        ROUTE_B,
        "--json",
    ]

    # When: running dry-run, then live run-training-plans for both routes, then training-report
    dry_rc = cli.main([*base_args, "--dry-run"])
    dry_env = json.loads(capsys.readouterr().out)
    validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", dry_env)
    assert dry_rc == 0 and launched == []
    assert [pt["point_id"] for pt in dry_env["data"]["routes"][0]["points"]] == list(
        ORDERED_FOUR_POINTS
    )

    summary_path = root / "build/training-run-summary.json"
    live_rc = cli.main([*base_args, "--output", str(summary_path)])
    live_env = json.loads(capsys.readouterr().out)
    validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", live_env)
    with closing(FileStore(root / STATE)) as store:
        report = training_report(root, store, plans_path)

    # Then: route A launched only its first 2 points; route B ran all 4; summary has run_id
    assert live_rc == 0 and summary_path.is_file()
    assert live_env["data"]["run_id"].startswith("run-")
    expected_launched = [
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]),
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]),
        *(plan_identity(ROUTE_B, pt) for pt in ORDERED_FOUR_POINTS),
        # Deferred second attempts for the three hang-limit stops after all first attempts finish.
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]),
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]),
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]),
    ]
    assert launched == expected_launched
    assert live_env["data"]["executed_count"] == len(expected_launched)
    assert live_env["data"]["stopped_at_step_limit_count"] == _EXPECTED_STOPPED_COUNT
    assert live_env["data"]["skipped_after_route_stop_count"] == _EXPECTED_SKIPPED_COUNT
    assert live_env["data"]["failed_count"] == 0
    route_a_summary, route_b_summary = live_env["data"]["routes"]
    assert route_a_summary["ended_at_second_step_safety_stop"] is True
    assert route_b_summary["ended_at_second_step_safety_stop"] is False
    assert route_a_summary["points"][0]["attempt_number"] == _EXPECTED_SKIPPED_COUNT
    assert route_a_summary["points"][0]["retry_trigger"] == "hang_limit"
    assert route_a_summary["points"][0]["prior_attempt"]["attempt_number"] == 1
    _assert_stopped_report_rows(report)


def test_should_scope_route_stops_to_latest_run_when_rerunning_double_stop_and_fixed_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Given: a prepared 4-point grid across two routes
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root))
    plans_path = root / OUTPUT / "training-plans.json"
    outcomes = {
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]): "step_limit_zero",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[3]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[0]): "step_limit_partial",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[1]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_B, ORDERED_FOUR_POINTS[3]): "scored",
    }
    launched: list[str] = []
    install_fake_executor(monkeypatch, outcomes, launched)
    both_args = [
        "run-training-plans",
        "--repository-root",
        str(root),
        "--state-root",
        str(root / STATE),
        "--plans",
        str(plans_path),
        "--route",
        ROUTE_A,
        "--route",
        ROUTE_B,
        "--json",
    ]

    # When: running two consecutive double-stop runs (must NOT hit BENCH_FILE_CREATE), then fixing A
    rc1 = cli.main(both_args)
    env1 = json.loads(capsys.readouterr().out)
    rc2 = cli.main(both_args)
    env2 = json.loads(capsys.readouterr().out)
    assert rc1 == 0 and rc2 == 0 and env1["data"]["run_id"] != env2["data"]["run_id"]
    with closing(FileStore(root / STATE)) as store:
        report_after_second = training_report(root, store, plans_path)
    _assert_stopped_report_rows(report_after_second)

    outcomes[plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])] = "scored"
    outcomes[plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1])] = "scored"
    launched.clear()
    rc3 = cli.main(
        [
            "run-training-plans",
            "--repository-root",
            str(root),
            "--state-root",
            str(root / STATE),
            "--plans",
            str(plans_path),
            "--route",
            ROUTE_A,
            "--json",
        ]
    )
    env3 = json.loads(capsys.readouterr().out)
    with closing(FileStore(root / STATE)) as store:
        report_after_fix = training_report(root, store, plans_path)

    # Then: fixing route A supersedes earlier stop records and reports all 4 measured points
    assert rc3 == 0 and env3["data"]["skipped_after_route_stop_count"] == 0
    assert launched == [plan_identity(ROUTE_A, pt) for pt in ORDERED_FOUR_POINTS]
    rows = _rows_by_key(report_after_fix)
    for point_id in ORDERED_FOUR_POINTS:
        assert rows[ROUTE_A, point_id]["status"] == "measured"
        assert require_object(rows[ROUTE_A, point_id]["step_times"], "t")["outcome"] == "scored"
    assert rows[ROUTE_B, ORDERED_FOUR_POINTS[3]]["status"] == "measured"


def _assert_busy_abort_partial_run(
    root: Path,
    store: FileStore,
    plans_path: Path,
    opts: TrainingRunOptions,
) -> None:
    with pytest.raises(BenchmarkError, match="host busy") as err_busy:
        run_training_plans(root, store, plans_path, opts)
    assert err_busy.value.code == MACHINE_BUSY
    run_dirs = sorted((root / STATE / "training-route-stops").iterdir())
    partial_run = json.loads((run_dirs[-1] / f"route-{ROUTE_A}.json").read_bytes())
    assert partial_run["ended_at_second_step_safety_stop"] is False
    assert list(partial_run["point_bundles"]) == [ORDERED_FOUR_POINTS[0]]
    assert partial_run["skipped_point_ids"] == []
    busy_rows = _rows_by_key(training_report(root, store, plans_path))
    assert (
        require_object(busy_rows[ROUTE_A, ORDERED_FOUR_POINTS[0]]["step_times"], "t")["outcome"]
        == "scored"
    )
    assert busy_rows[ROUTE_A, ORDERED_FOUR_POINTS[1]]["status"] == "no_estimate"
    assert busy_rows[ROUTE_A, ORDERED_FOUR_POINTS[3]]["status"] == "measured"


def test_should_keep_report_buildable_when_reruns_stop_rerun_single_point_or_abort_busy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared 4-point grid where Run 1 measures all 4 points cleanly on ROUTE_A
    root = four_point_checkout(tmp_path, monkeypatch)
    index = prepared_index(root, plan_options(root, ROUTE_A))
    plans_path = root / OUTPUT / "training-plans.json"
    outcomes = {plan_identity(ROUTE_A, pt): "scored" for pt in ORDERED_FOUR_POINTS}
    launched: list[str] = []
    run_point = install_fake_executor(monkeypatch, outcomes, launched)
    opts = TrainingRunOptions(
        routes=(ROUTE_A,),
        retry_when_busy=False,
        dry_run=False,
        output_path=None,
        deferred_retries=False,
    )

    # When: Run 1 scores all 4 points, then Run 2 hits 2 step-safety stops and skips points 2 & 3
    with closing(FileStore(root / STATE)) as store:
        run_training_plans(root, store, plans_path, opts)
        measured_report = training_report(root, store, plans_path)
        for pt in ORDERED_FOUR_POINTS:
            assert _rows_by_key(measured_report)[ROUTE_A, pt]["status"] == "measured"

        outcomes[plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])] = "step_limit_partial"
        outcomes[plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1])] = "step_limit_zero"
        run_training_plans(root, store, plans_path, opts)
        stopped_report = training_report(root, store, plans_path)

        # Then: Run 2 cells and stops are read from the same run (no conflict with Run 1 cells)
        rows = _rows_by_key(stopped_report)
        assert rows[ROUTE_A, ORDERED_FOUR_POINTS[0]]["status"] == "measured"
        assert (
            require_object(rows[ROUTE_A, ORDERED_FOUR_POINTS[0]]["step_times"], "t")["outcome"]
            == "scored_outside_plan_limits"
        )
        assert rows[ROUTE_A, ORDERED_FOUR_POINTS[1]]["status"] == "no_estimate"
        for skipped_pt in ORDERED_FOUR_POINTS[2:]:
            assert (
                rows[ROUTE_A, skipped_pt]["status"],
                rows[ROUTE_A, skipped_pt]["outcome"],
                rows[ROUTE_A, skipped_pt]["reason"],
            ) == ("no_result", EXPECTED_UNMEASURABLE, EXPECTED_ROUTE_STOP_REASON)

        # And: a newer single-point rerun of point 0 shows its newer scored result (not hidden)
        pts_by_id = {str(point["point_id"]): point for point in route_points(index)[ROUTE_A]}
        p0_plan = root / str(require_object(pts_by_id[ORDERED_FOUR_POINTS[0]]["plan"], "p")["path"])
        outcomes[plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])] = "scored"
        run_point(root, store, p0_plan)
        after_single = training_report(root, store, plans_path)
        assert (
            require_object(
                _rows_by_key(after_single)[ROUTE_A, ORDERED_FOUR_POINTS[0]]["step_times"], "t"
            )["outcome"]
            == "scored"
        )
        assert _rows_by_key(after_single)[ROUTE_A, ORDERED_FOUR_POINTS[2]]["reason"] == (
            EXPECTED_ROUTE_STOP_REASON
        )

        # And: a MACHINE_BUSY abort mid-route persists its partial run record with ended=False
        busy_calls = 0
        busy_on_call = 2

        def busy_on_second(
            repo_root: Path,
            route_store: FileStore,
            plan_path: Path,
            *,
            retry_when_busy: bool = False,
        ) -> JsonObject:
            nonlocal busy_calls
            assert retry_when_busy is False
            busy_calls += 1
            if busy_calls == busy_on_call:
                raise BenchmarkError(MACHINE_BUSY, "host busy")
            return run_point(repo_root, route_store, plan_path)

        monkeypatch.setattr(
            "kamerton_benchmark.training_timing.runner.execute_plan_in_store", busy_on_second
        )
        _assert_busy_abort_partial_run(root, store, plans_path, opts)


def test_should_refuse_unknown_routes_and_non_singleton_bundles_when_running_plans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a prepared single-route index
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_A))
    plans_path = root / OUTPUT / "training-plans.json"

    # When: selecting an unknown route or returning 0 or 2 result bundles from an attempt
    with closing(FileStore(root / STATE)) as store:
        with pytest.raises(BenchmarkError, match="unknown training route") as err_route:
            run_training_plans(
                root,
                store,
                plans_path,
                TrainingRunOptions(
                    routes=("nonexistent-route",),
                    retry_when_busy=False,
                    dry_run=True,
                    output_path=None,
                ),
            )
        # Then: runner refuses both defects fail-closed with BENCH_TRAINING_RUN
        assert err_route.value.code == "BENCH_TRAINING_RUN"

        for bad_bundles in ([], ["results/a", "results/b"]):
            monkeypatch.setattr(
                "kamerton_benchmark.training_timing.runner.execute_plan_in_store",
                lambda *_a, _b=bad_bundles, **_kw: {"result_bundles": _b},
            )
            with pytest.raises(
                BenchmarkError, match="must produce one result bundle"
            ) as err_bundles:
                run_training_plans(
                    root,
                    store,
                    plans_path,
                    TrainingRunOptions(
                        routes=(ROUTE_A,), retry_when_busy=False, dry_run=False, output_path=None
                    ),
                )
            assert err_bundles.value.code == "BENCH_TRAINING_RUN"
