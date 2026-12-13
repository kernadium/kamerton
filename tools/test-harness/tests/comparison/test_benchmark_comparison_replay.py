"""Synthetic refusal controls on the comparison's predeclared retained closure."""

from __future__ import annotations

from dataclasses import replace

import pytest
from kamerton_benchmark.comparison.comparison_execution import run_comparison
from kamerton_benchmark.comparison.comparison_inputs import prepare_comparison
from kamerton_benchmark.comparison.comparison_replay import comparison_report
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.queue_control import control_queue

import comparison.test_benchmark_comparison_execution as comparison_fixtures

synthetic_comparison = comparison_fixtures.synthetic_comparison
SyntheticComparison = comparison_fixtures.SyntheticComparison


@pytest.mark.parametrize("budget", [pytest.param(0, id="zero"), pytest.param(4, id="four")])
def test_should_refuse_queue_creation_when_predeclared_budget_is_invalid(
    synthetic_comparison: SyntheticComparison,
    budget: int,
) -> None:
    # Given: a caller has not declared a valid one-to-three-block bound.
    fixture = synthetic_comparison
    # When: comparison preparation rejects the request, before taking a measurement lock.
    with pytest.raises(BenchmarkError, match="predeclared block budget must be 1-3") as caught:
        prepare_comparison(replace(fixture.request, block_budget=budget))
    # Then: no run, queue item or fabricated comparison is produced.
    assert caught.value.code == "BENCH_COMPARISON_BUDGET" and fixture.store.jobs() == ()


def test_should_refuse_mixed_tasks_when_change_plan_names_another_profile(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: the change arm's valid plan names a different task profile.
    fixture = synthetic_comparison
    path = fixture.request.change.plan_path
    plan = load_json(path, "change plan")
    require_object(require_array(plan["cells"], "cells")[0], "cell")["profile_id"] = "another-task"
    path.write_bytes(canonical_json_bytes(plan))
    # When: preparation compares the complete task/route/MEAS contract.
    with pytest.raises(BenchmarkError, match="workload, route or MEAS inputs differ") as caught:
        prepare_comparison(fixture.request)
    # Then: different work is not treated as a tuning gain.
    assert caught.value.code == "BENCH_COMPARISON_CONTRACT"


def test_should_refuse_dirty_source_when_change_worktree_has_untracked_code(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: a new untracked source file makes the otherwise valid change worktree dirty.
    fixture = synthetic_comparison
    (fixture.request.change.root / "untracked-test-source.py").write_bytes(b"# test-owned\n")
    # When: the harness independently queries clean Git source identities.
    with pytest.raises(BenchmarkError, match="exact consumed source is unavailable") as caught:
        prepare_comparison(fixture.request)
    # Then: neither a snapshot echo nor the caller's hash substitutes for actual source.
    assert caught.value.code == "BENCH_ENGINE_SOURCE" and fixture.store.jobs() == ()


def test_should_respect_pause_when_dispatching_next_comparison_item(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: ordinary queue dispatch is paused before the first comparison item.
    fixture = synthetic_comparison
    control_queue(fixture.store, "pause", None, 0, "pause-comparison")
    # When: the fresh item uses the existing begin-attempt dispatch control.
    with pytest.raises(BenchmarkError, match="paused") as caught:
        run_comparison(fixture.store, replace(fixture.request, expected_revision=1))
    # Then: no synthetic engine execution or completion bypasses the pause.
    assert caught.value.code == "BENCH_QUEUE_PAUSED" and fixture.observed_locks == []
    assert not (fixture.directory / "complete.json").exists()


def rewrite_run(fixture: SyntheticComparison, ordinal: int, run: JsonObject) -> None:
    """Deliberately rehash a test-owned closure to exercise semantic, not only hash, refusals."""
    path = fixture.directory / f"run-{ordinal:02d}.json"
    bundle = fixture.store.root / str(run["bundle"])
    for field in ("raw", "report"):
        (bundle / f"{field}.json").write_bytes(canonical_json_bytes(run[field]))
    path.write_bytes(canonical_json_bytes(run))
    terminal_path = fixture.directory / "complete.json"
    terminal = load_json(terminal_path, "completion")
    require_array(terminal["runs"], "references")[ordinal] = file_record(fixture.store.root, path)
    terminal_path.write_bytes(canonical_json_bytes(terminal))


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("source", id="different-source"),
        pytest.param("lock", id="different-lock"),
        pytest.param("build", id="different-change-build"),
    ],
)
def test_should_refuse_rehashed_records_when_source_lock_or_arm_build_is_inconsistent(
    synthetic_comparison: SyntheticComparison,
    fault: str,
) -> None:
    # Given: a complete synthetic block with a semantically altered second change member.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    run = load_json(fixture.directory / "run-02.json", "run")
    raw = require_object(run["raw"], "raw")
    if fault == "source":
        require_object(raw["binding"], "binding")["source_tree"] = "f" * 40
        code, message = "BENCH_COMPARISON_SOURCE", "declared clean arm"
    elif fault == "lock":
        require_object(raw["measurement_lock"], "lock")["inode"] = 0
        code, message = "BENCH_COMPARISON_LOCK", "different lock acquisition"
    else:
        identity = require_object(
            require_object(run["report"], "report")["route_identity"], "route"
        )
        identity["executable_sha256"] = "f" * 64
        code, message = "BENCH_COMPARISON_BUILD", "changed source/build identity"
    rewrite_run(fixture, 2, run)
    # When: byte-consistent fixture replay still enforces the predeclared source/lock/build meaning.
    with pytest.raises(BenchmarkError, match=message) as caught:
        comparison_report(fixture.store.root, fixture.directory)
    # Then: rehashing cannot turn a different build or lock session into this comparison.
    assert caught.value.code == code


def test_should_refuse_overlap_when_run_timestamps_are_not_consecutive(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: the second run's test-owned metadata falsely begins before the first finishes.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    first = load_json(fixture.directory / "run-00.json", "first run")
    second = load_json(fixture.directory / "run-01.json", "second run")
    second["started_ns"] = first["started_ns"]
    rewrite_run(fixture, 1, second)
    # When: replay checks the sequential run boundaries in addition to ABBA labels.
    with pytest.raises(BenchmarkError, match="runs overlapped or moved") as caught:
        comparison_report(fixture.store.root, fixture.directory)
    # Then: a nonconsecutive session is refused.
    assert caught.value.code == "BENCH_COMPARISON_ORDER"


def test_should_refuse_reused_baseline_when_last_run_points_to_the_first_ordinary_job(
    synthetic_comparison: SyntheticComparison,
) -> None:
    # Given: a complete session whose final baseline is replaced by the first one's same job.
    fixture = synthetic_comparison
    run_comparison(fixture.store, fixture.request)
    first = load_json(fixture.directory / "run-00.json", "first baseline")
    last = load_json(fixture.directory / "run-03.json", "last baseline")
    for field in ("bundle", "raw", "report"):
        last[field] = first[field]
    rewrite_run(fixture, 3, last)
    # When: replay considers every distinct ordinary job, not merely four labels.
    with pytest.raises(BenchmarkError, match="ordinary job supplied more than one run") as caught:
        comparison_report(fixture.store.root, fixture.directory)
    # Then: replay does not credit the same measurement twice.
    assert caught.value.code == "BENCH_COMPARISON_REUSE"
