"""Deferred retry recovery and resumed skipped-point tests for the training runner."""

from __future__ import annotations

import subprocess
from contextlib import closing
from pathlib import Path

import pytest
from fixture_git_support import stage_fixture_git
from kamerton_benchmark import cli
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.runtime.git_runner import HEX_OBJECT_ID_PATTERN, open_git_runner
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.training_timing import plan_identity
from kamerton_benchmark.training_timing import runner as training_runner
from kamerton_benchmark.training_timing.runner import TrainingRunOptions, run_training_plans
from kamerton_benchmark.training_timing.training_report import training_report

from training_timing.test_training_runner import (
    _EXPECTED_SKIPPED_COUNT,
    ORDERED_FOUR_POINTS,
    ROUTE_A,
    _rows_by_key,
    four_point_checkout,
    install_fake_executor,
)
from training_timing.training_plan_support import (
    OUTPUT,
    REPOSITORY_ROOT,
    STATE,
    plan_options,
    prepared_index,
)


def test_should_resume_skipped_points_when_deferred_hang_retry_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Route A hits two hang stops on Pass 1, then Point 0 recovers on its deferred retry.
    root = four_point_checkout(tmp_path, monkeypatch)
    prepared_index(root, plan_options(root, ROUTE_A))
    plans_path = root / OUTPUT / "training-plans.json"
    p0_id = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])
    outcomes = {
        p0_id: "step_limit_partial",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1]): "step_limit_zero",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2]): "scored",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[3]): "scored",
    }
    launched: list[str] = []
    orig_run = install_fake_executor(monkeypatch, outcomes, launched)

    def recover_p0_on_second(
        repo_root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        del retry_when_busy
        if launched.count(p0_id) >= 1:
            outcomes[p0_id] = "scored"
        return orig_run(repo_root, route_store, plan_path)

    monkeypatch.setattr(training_runner, "execute_plan_in_store", recover_p0_on_second)
    # When: running Route A with default deferred retries enabled and generating training_report.
    with closing(FileStore(root / STATE)) as store:
        summary = run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,), retry_when_busy=False, dry_run=False, output_path=None
            ),
        )
        report = training_report(root, store, plans_path)
    # Then: Point 0 recovers, skipped points 2 & 3 execute cleanly, and training_report verifies.
    # Outside a Git checkout, source_commit is omitted (not copied from expected_source_commit).
    assert "source_commit" not in summary
    route_entry = require_object(require_array(summary["routes"], "routes")[0], "route")
    assert route_entry["ended_at_second_step_safety_stop"] is False
    assert summary["skipped_after_route_stop_count"] == 0
    assert summary["stopped_at_step_limit_count"] == 1
    rows = _rows_by_key(report)
    assert rows[ROUTE_A, ORDERED_FOUR_POINTS[0]]["status"] == "measured"
    assert rows[ROUTE_A, ORDERED_FOUR_POINTS[2]]["status"] == "measured"
    assert rows[ROUTE_A, ORDERED_FOUR_POINTS[3]]["status"] == "measured"


def test_should_give_resumed_skipped_point_one_deferred_retry_when_it_crashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a real Git checkout where Route A hits two hang stops on Pass 1, both recover on
    # Attempt 2, then resumed P2 crashes on both its first execution and its deferred retry.
    root = four_point_checkout(tmp_path, monkeypatch)
    git_exe = open_git_runner(REPOSITORY_ROOT).executable
    subprocess.run([git_exe, "init", "-q"], cwd=root, check=True)
    stage_fixture_git(root)
    subprocess.run([git_exe, "config", "user.name", "Test"], cwd=root, check=True)
    subprocess.run([git_exe, "config", "user.email", "test@example.invalid"], cwd=root, check=True)
    subprocess.run([git_exe, "commit", "--allow-empty", "-q", "-m", "init"], cwd=root, check=True)
    expected_head = subprocess.run(
        [git_exe, "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
    ).stdout.strip()
    prepared_index(root, plan_options(root, ROUTE_A))
    plans_path = root / OUTPUT / "training-plans.json"
    p0_id = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[0])
    p1_id = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[1])
    p2_id = plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[2])
    outcomes = {
        p0_id: "step_limit_partial",
        p1_id: "step_limit_zero",
        p2_id: "scored",
        plan_identity(ROUTE_A, ORDERED_FOUR_POINTS[3]): "scored",
    }
    launched: list[str] = []
    orig_run = install_fake_executor(monkeypatch, outcomes, launched)
    p2_attempts = [0]

    def recover_then_crash_p2(
        repo_root: Path, route_store: FileStore, plan_path: Path, *, retry_when_busy: bool = False
    ) -> JsonObject:
        del retry_when_busy
        plan_id = load_plan(repo_root, plan_path).plan_id
        if plan_id == p0_id and launched.count(p0_id) >= 1:
            outcomes[p0_id] = "scored"
        if plan_id == p1_id and launched.count(p1_id) >= 1:
            outcomes[p1_id] = "scored"
        if plan_id == p2_id:
            p2_attempts[0] += 1
            launched.append(p2_id)
            raise BenchmarkError("BENCH_WORKER_EXIT", "worker died unexpectedly")
        return orig_run(repo_root, route_store, plan_path)

    monkeypatch.setattr(training_runner, "execute_plan_in_store", recover_then_crash_p2)
    # When: running Route A with default deferred retries enabled.
    with closing(FileStore(root / STATE)) as store:
        summary = run_training_plans(
            root,
            store,
            plans_path,
            TrainingRunOptions(
                routes=(ROUTE_A,), retry_when_busy=False, dry_run=False, output_path=None
            ),
        )
    # Then: resumed P2 receives exactly ONE deferred retry (2 executions total, never 3).
    assert p2_attempts[0] == _EXPECTED_SKIPPED_COUNT
    raw_commit = summary.get("source_commit")
    assert raw_commit == expected_head
    assert isinstance(raw_commit, str) and HEX_OBJECT_ID_PATTERN.fullmatch(raw_commit) is not None
    training_envelope: JsonObject = {
        "schema": cli.COMMAND_SCHEMA,
        "command": "run-training-plans",
        "status": "success",
        "errors": [],
        "data": summary,
    }
    validate_public_document(REPOSITORY_ROOT, "command-envelope.schema.json", training_envelope)
    route_entry = require_object(require_array(summary["routes"], "routes")[0], "route")
    points = [require_object(item, "pt") for item in require_array(route_entry["points"], "points")]
    assert points[2]["attempt_number"] == _EXPECTED_SKIPPED_COUNT
    assert points[2]["retry_trigger"] == "crash"
    prior_p2 = require_object(points[2]["prior_attempt"], "p2 prior")
    assert prior_p2["error_code"] == "BENCH_WORKER_EXIT"
    assert points[3]["status"] == "completed"
