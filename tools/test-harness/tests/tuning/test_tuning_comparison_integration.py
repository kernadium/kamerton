"""Synthetic queue/lock/pilot/replay integration; no numerical or engine timing evidence."""

from __future__ import annotations

from contextlib import closing
from functools import partial
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import create_measurement_repository, measurement_parameters
from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import _git_executable, run_git
from kamerton_benchmark.adaptive.adaptive_collection import AdaptiveLimitError
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.comparison import comparison_execution, comparison_inputs, comparison_replay
from kamerton_benchmark.comparison.comparison_execution import run_comparison
from kamerton_benchmark.comparison.comparison_inputs import (
    ComparisonArm,
    ComparisonRequest,
    prepare_comparison,
)
from kamerton_benchmark.comparison.comparison_replay import comparison_report
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.models import BenchmarkPlan, load_plan
from kamerton_benchmark.results.execution import fail_attempt
from kamerton_benchmark.runtime.runtime_identity import source_identity
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.queue_authority import observe_held_lock
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.tuning.tuning_parameters import validate_tuning_declaration
from repeatability.test_benchmark_repeatability import (
    _fingerprint as synthetic_repeatability_fingerprint,
)

_PILOT_AND_SCORE_RUNS = 32
_ARM_MEMORY_RUNS = 2


def test_should_refuse_before_pair_when_source_projection_differs_despite_same_engine_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: one real synthetic source declaration with a planted second-arm source mismatch.
    fake = create_measurement_repository(
        tmp_path, parameters=measurement_parameters(tmp_path / "machine.lock")
    )
    declare_synthetic_inputs(fake.root, "dotnet_educational")
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "synthetic source mismatch control")
    (fake.root / "build/tuning.json").write_bytes(canonical_json_bytes(tuning_configuration()))
    arm = ComparisonArm(fake.root, fake.plan)
    request = ComparisonRequest(
        arm, arm, None, 0, "source-mismatch", _git_executable(), Path("build/tuning.json")
    )
    original = comparison_inputs._arm_source
    calls: list[JsonObject] = []

    def crossed_source(root: Path, plan: object, executable: Path | None) -> JsonObject:
        source = original(root, cast(BenchmarkPlan, plan), executable)
        if calls:
            source = {**source, "source_tree": "0" * 40}
        calls.append(source)
        return source

    monkeypatch.setattr(comparison_inputs, "_arm_source", crossed_source)
    # When: comparison preparation joins the same-build before pair before any execution.
    with pytest.raises(BenchmarkError, match="fresh same-build") as caught:
        prepare_comparison(request)
    # Then: matching engine bytes cannot hide a different authenticated source projection.
    assert caught.value.code == "BENCH_TUNING_BEFORE"


def tuning_configuration() -> JsonObject:
    return {
        "mode": "tuning_v1",
        "purpose": "before",
        "baseline_selection": "frozen_before",
        "fixed_work_count": 2,
        "pilot_block_count": 4,
        "minimum_scored_blocks": 4,
        "wall_budget_seconds": 60,
        "one_step_check": False,
        "selection_history": [],
        "transport": "startup_inclusive",
        "warmup": None,
    }


@pytest.mark.parametrize(
    "mutation",
    [
        None,
        "drop",
        "freeze",
        "order",
        "fitness",
        "public_schema",
        "memory_failure",
        "memory_limit",
        "memory_result",
        "memory_machine",
        "memory_identity",
        "repeatability",
    ],
    ids=[
        "case-0-none",
        "case-1-drop",
        "case-2-freeze",
        "case-3-order",
        "case-4-fitness",
        "case-5-public-schema",
        "failed-required-arm-memory",
        "deadline-in-required-arm-memory",
        "tampered-memory-result",
        "machine-failure-is-hard",
        "identity-failure-is-hard",
        "observed-output-mismatch-fix-required",
    ],
)
def test_should_use_existing_queue_lock_and_replay_every_fresh_pilot_and_fixed_score_when_checked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str | None,
) -> None:
    # Given: one synthetic build supplies fresh A/A arms, not saved times or native measurements.
    fake = create_measurement_repository(
        tmp_path, parameters=measurement_parameters(tmp_path / "machine.lock")
    )
    declare_synthetic_inputs(fake.root, "dotnet_educational")
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "explicit synthetic source declarations")
    config = fake.root / "build/tuning.json"
    config.write_bytes(canonical_json_bytes(tuning_configuration()))
    arm = ComparisonArm(fake.root, fake.plan)
    request = ComparisonRequest(
        arm, arm, None, 0, "tuning-new", _git_executable(), Path("build/tuning.json")
    )
    calls: list[JsonObject] = []

    monkeypatch.setattr(comparison_execution, "run_job", partial(_synthetic_job, (calls, mutation)))
    # This synthetic test isolates sequencing; real completion has separate controls.
    monkeypatch.setattr(comparison_replay, "verify_result_bundle", lambda _bundle: {})
    with closing(FileStore(fake.root / "build/benchmark", actor="operator")) as store:
        # When: run_comparison acquires its real continuous lock and queue authority.
        report = run_comparison(store, request)
        result = require_object(report["result"], "result")
        memory = require_object(result["arm_peak_memory"], "arm memory")
        directory = store.root / "comparisons/tuning-new"
        if mutation in {"memory_limit", "memory_machine", "memory_identity"}:
            _assert_hard_memory_failure(report, mutation, len(calls))
            assert report == comparison_report(store.root, directory)
            return
        expected_runs = _PILOT_AND_SCORE_RUNS + _ARM_MEMORY_RUNS
        assert len(calls) == expected_runs and len(store.jobs()) == expected_runs
        assert [row["stage"] for row in calls] == ["pilot"] * 16 + ["score"] * 16 + [
            "arm_memory"
        ] * 2
        assert [row["label"] for row in calls] == (
            ["baseline", "change", "change", "baseline"] * 8 + ["baseline", "change"]
        )
        assert [row["supplemental_run"] for row in calls] == [
            "deferred"
        ] * _PILOT_AND_SCORE_RUNS + ["arm_peak_memory"] * 2
        assert set(memory) == {"baseline", "change"}
        assert result["direction"] == "inconclusive"
        assert result["complete_frozen_score"] is True
        assert result["fitness_checks_passed"] is (mutation != "fitness")
        _verify_observed_repeatability(result, mismatched=mutation == "repeatability")
        assert report == comparison_report(store.root, directory)
        if mutation == "memory_failure":
            assert report["failure"] is None
            for value in memory.values():
                row = require_object(value, "unavailable arm memory")
                assert row["status"] == "unavailable"
                assert (
                    require_object(row["reason"], "ordinary failure")["code"] == "BENCH_ENGINE_EXIT"
                )
            # Valid completed speed survives an ordinary untimed memory failure.
            assert result["change_over_baseline"] == "1"
            return
        if mutation == "public_schema":
            validate_public_document(
                Path(__file__).resolve().parents[4],
                "command-envelope.schema.json",
                {
                    "schema": COMMAND_SCHEMA,
                    "command": "comparison.run",
                    "status": "success",
                    "errors": [],
                    "data": report,
                },
            )
            return
        if mutation in (None, "fitness", "repeatability"):
            return
        _corrupt_comparison(store, directory, mutation)
        # Then: deleting a score, relabelling order or replacing the freeze fails replay.
        with pytest.raises(BenchmarkError):
            comparison_report(store.root, directory)


def _assert_hard_memory_failure(report: JsonObject, mutation: str, run_count: int) -> None:
    failure = require_object(report["failure"], "failure")
    result = require_object(report["result"], "result")
    memory = require_object(result["arm_peak_memory"], "arm memory")
    assert (
        failure["error_code"]
        == {
            "memory_limit": "BENCH_TUNING_WALL",
            "memory_machine": "BENCH_MEAS_FITNESS",
            "memory_identity": "BENCH_COMPARISON_SOURCE",
        }[mutation]
    )
    assert run_count == _PILOT_AND_SCORE_RUNS + 1
    assert result["complete_frozen_score"] is False
    assert result["direction"] == "inconclusive"
    assert all(
        require_object(value, "arm memory")["status"] != "unavailable" for value in memory.values()
    )


def _verify_observed_repeatability(result: JsonObject, *, mismatched: bool) -> None:
    assessments = require_object(result["repeatability"], "repeatability by arm")
    assert require_object(assessments["change"], "change repeats")["status"] == "matched"
    baseline = require_object(assessments["baseline"], "baseline repeats")
    assert baseline["status"] == ("mismatched" if mismatched else "matched")
    assert result["repeatability_fix_required"] is mismatched
    assert (
        require_object(baseline["cost_exception"], "unjoined paired cost")["status"]
        == "not_assessed"
    )
    if mismatched:
        assert result["change_over_baseline"] == "0.5"
        assert result["interval_status"] == "observed"
        assert result["within_three_percent_margin"] is False
        # A precise tuning speedup is not paired cost evidence for enabling repeatability.


def _scored_repeatability_sample(calls: list[JsonObject], mutation: str | None) -> JsonObject:
    """Bind each synthetic scored invocation, planting only the selected first-score mismatch."""
    fingerprint = synthetic_repeatability_fingerprint(len(calls))
    if mutation == "repeatability" and sum(row["stage"] == "score" for row in calls) == 1:
        require_object(require_array(fingerprint["outputs"], "outputs")[0], "output")["sha256"] = (
            "0" * 64
        )
    return {"repeatability_fingerprint": fingerprint}


def _synthetic_job(
    control: tuple[list[JsonObject], str | None],
    root: Path,
    store: FileStore,
    job: JsonObject,
    _attempt: str,
    **options: JsonValue,
) -> JsonObject:
    calls, mutation = control
    assert options["retry_abandoned"] is False
    lock = require_object(options["acquired_lock"], "lock")
    assert observe_held_lock(lock)["valid"] is True
    context = require_object(options["adaptive_context"], "context")
    if context["stage"] in {"score", "arm_memory"}:
        assert (store.root / "comparisons/tuning-new/tuning-freeze.json").exists()
    calls.append(context)
    plan = load_plan(root, Path(str(job["plan_path"])))
    bundle = store.create_work_directory(str(job["job_id"]), plan.cells[0].cell_id)
    source = source_identity(
        root, engine_id=plan.cells[0].engine_id, git_executable=_git_executable()
    )
    raw: JsonObject = {
        "job_id": job["job_id"],
        "binding": source,
        "measurement_lock": lock,
        "plan_sha256": plan.source_sha256,
        "tuning": {"context": context},
    }
    if context["stage"] == "warm_calibration":
        require_object(raw["tuning"], "tuning")["sample"] = {
            "session_stability": {"first_stable_work": 1, "stable_work_counts": [1, 2, 3]}
        }
    if context["stage"] == "score":
        require_object(raw["tuning"], "tuning")["sample"] = _scored_repeatability_sample(
            calls, mutation
        )
    config = require_object(
        require_object(context["declaration"], "declaration")["tuning"], "tuning"
    )
    report: JsonObject = {
        "route_identity": source,
        "qualification": "unqualified",
        "tuning": {
            "duration_ns": None
            if context["stage"] == "arm_memory"
            else 50
            if mutation == "repeatability" and context["label"] == "change"
            else 100,
            "scope": "untimed_arm_memory"
            if context["stage"] == "arm_memory"
            else config["transport"],
            "fitness_complaints": ["planted"]
            if (mutation == "fitness" and context["stage"] != "arm_memory")
            or (mutation == "memory_machine" and context["stage"] == "arm_memory")
            else [],
        },
    }
    if context["supplemental_run"] == "arm_peak_memory":
        raw["memory_run"] = {
            "status": "failed" if mutation == "memory_failure" else "succeeded",
            "step_count": context["memory_work_count"],
            "error": {"code": "BENCH_ENGINE_EXIT", "message": "synthetic ordinary memory failure"}
            if mutation == "memory_failure"
            else None,
        }
        report["memory_observations"] = {"run_status": "succeeded", "reading": "synthetic_only"}
    store.create_once_bytes(bundle / "plan.json", (root / plan.source_path).read_bytes())
    store.create_once_json(bundle / "raw.json", raw)
    store.create_once_json(bundle / "report.json", report)
    if mutation == "memory_limit" and context["supplemental_run"] == "arm_peak_memory":
        raise AdaptiveLimitError("wall_time_seconds")
    if mutation == "memory_identity" and context["stage"] == "arm_memory":
        failure = BenchmarkError("BENCH_COMPARISON_SOURCE", "synthetic memory identity drift")
        fail_attempt(store, str(job["job_id"]), _attempt, failure, [])
        raise failure
    return {
        "result_bundles": [bundle.relative_to(store.root).as_posix()],
        "skipped_cell_ids": [],
    }


def _corrupt_comparison(store: FileStore, directory: Path, mutation: str) -> None:
    terminal = load_json(directory / "complete.json", "terminal")
    runs = require_array(terminal["runs"], "runs")
    if mutation == "drop":
        terminal["runs"] = runs[:-1]
    elif mutation == "memory_result":
        memory = require_object(
            require_object(terminal["result"], "result")["arm_peak_memory"], "memory"
        )
        require_object(memory["baseline"], "baseline")["step_count"] = 1
    elif mutation == "order":
        runs[1], runs[2] = runs[2], runs[1]
    else:
        frozen = load_json(directory / "tuning-freeze.json", "freeze")
        require_object(frozen["plan"], "plan")["scored_block_count"] = 3
        (directory / "tuning-freeze.json").write_bytes(canonical_json_bytes(frozen))
        terminal["tuning_freeze"] = file_record(store.root, directory / "tuning-freeze.json")
    (directory / "complete.json").write_bytes(canonical_json_bytes(terminal))


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "adaptive_v1"),
        ("transport", "automatic"),
        ("fixed_work_count", True),
        ("wall_budget_seconds", 1801),
        ("one_step_check", "false"),
        ("purpose", "winner"),
        ("selection_history", [{"path": "x"}]),
        ("warmup", {"batch_work_count": 1, "calibration_work_count": 1}),
    ],
    ids=[
        "case-0-mode-adaptive-v1",
        "case-1-transport-automatic",
        "case-2-fixed-work-count-true",
        "case-3-wall-budget-seconds-1801",
        "case-4-one-step-check-false",
        "case-5-purpose-winner",
        "case-6-selection-history-path-x",
        "case-7-warmup-batch-work-count-1-calibration-work-count",
    ],
)
def test_should_reject_unknown_or_malformed_tuning_declarations_when_checked(
    field: str, value: JsonValue
) -> None:
    # Given: this closed internal mode has no adaptive/official/override alias.
    # When: the declared input is submitted to the subject.
    # Then: the assertions below check the documented outcome.
    configuration = tuning_configuration()
    configuration[field] = value
    with pytest.raises(BenchmarkError):
        validate_tuning_declaration(configuration, 2045)


def test_should_reject_session_work_exceeding_the_unchanged_cumulative_cap_when_checked() -> None:
    # Given: individually admissible counts whose warm+scored sum is not admitted.
    configuration = tuning_configuration()
    configuration.update(
        transport="ordinary_session",
        fixed_work_count=2,
        warmup={"batch_work_count": 1, "calibration_work_count": 2044},
    )
    # When: no transport loophole lifts the ordinary training cap.
    # Then: the assertion checks this exact declared outcome.
    with pytest.raises(BenchmarkError, match="exceeds ordinary count cap"):
        validate_tuning_declaration(configuration, 2045)
