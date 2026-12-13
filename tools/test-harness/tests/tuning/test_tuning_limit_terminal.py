"""Declared-limit control flow uses real queue/terminal custody, not engine timing."""

from __future__ import annotations

from contextlib import closing
from functools import partial
from pathlib import Path

import pytest
from benchmark_measurement_support import create_measurement_repository, measurement_parameters
from benchmark_source_support import declare_synthetic_inputs
from benchmark_support import _git_executable, run_git
from kamerton_benchmark.adaptive.adaptive_collection import (
    AdaptiveLimitError,
    AdaptivePrelaunchLimitError,
)
from kamerton_benchmark.comparison import comparison_execution, comparison_replay
from kamerton_benchmark.comparison.comparison_inputs import ComparisonArm, ComparisonRequest
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_execution import CellAttempt, CellWork
from kamerton_benchmark.results import execution
from kamerton_benchmark.storage.queue_authority import observe_held_lock
from kamerton_benchmark.storage.store import ATTEMPT_SCHEMA, FileStore

from tuning.test_tuning_comparison_integration import _synthetic_job, tuning_configuration


def cell_limit(
    control: tuple[AdaptiveLimitError, list[Path]],
    _root: Path,
    store: FileStore,
    work: CellWork,
    expected: JsonObject,
    attempt: CellAttempt,
) -> tuple[Path, bool]:
    limit, markers = control
    assert observe_held_lock(require_object(attempt.lock, "lock"))["valid"] is True
    bundle = store.create_work_directory(str(expected["job_id"]), work.cell.cell_id)
    marker = bundle / "partial-limit-control.json"
    store.create_once_json(marker, {"retained": "unfinished input", "bound": str(limit)})
    markers.append(marker)
    raise limit


@pytest.mark.parametrize("prefix", [0, 1], ids=["first-invocation", "retained-prefix"])
@pytest.mark.parametrize(
    ("limit", "code"),
    [
        pytest.param(AdaptiveLimitError("wall_time_seconds"), "BENCH_TUNING_WALL", id="wall"),
        pytest.param(
            AdaptivePrelaunchLimitError("wall_time_seconds"),
            "BENCH_TUNING_WALL",
            id="prelaunch-wall",
        ),
        pytest.param(
            AdaptiveLimitError("retained_evidence"), "BENCH_TUNING_LIMIT", id="evidence-bound"
        ),
    ],
)
def test_should_retain_failed_attempt_and_partial_inputs_when_declared_bound_escapes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prefix: int,
    limit: AdaptiveLimitError,
    code: str,
) -> None:
    # Given: a real queue/lock around a controlled cell, without native work or clocks advancing.
    fake = create_measurement_repository(
        tmp_path, parameters=measurement_parameters(tmp_path / "machine.lock")
    )
    declare_synthetic_inputs(fake.root, "dotnet_educational")
    run_git(fake.root, "add", ".")
    run_git(fake.root, "commit", "--quiet", "-m", "bounded terminal control")
    configuration = fake.root / "build/tuning.json"
    configuration.write_bytes(canonical_json_bytes(tuning_configuration()))
    arm = ComparisonArm(fake.root, fake.plan)
    request = ComparisonRequest(
        arm, arm, None, 0, "bounded-terminal", _git_executable(), Path("build/tuning.json")
    )
    original = execution.run_job
    markers: list[Path] = []
    contexts: list[JsonObject] = []

    def invoke(
        root: Path, store: FileStore, job: JsonObject, attempt: str, **options: JsonValue
    ) -> JsonObject:
        if prefix and not contexts:
            result = _synthetic_job((contexts, None), root, store, job, attempt, **options)
            store.finish_attempt(
                str(job["job_id"]),
                attempt,
                {
                    "schema": ATTEMPT_SCHEMA,
                    "status": "succeeded",
                    "attempt_id": attempt,
                    "job_id": job["job_id"],
                    **result,
                },
            )
            return result
        return original(
            root,
            store,
            job,
            attempt,
            retry_abandoned=False,
            acquired_lock=require_object(options["acquired_lock"], "lock"),
            adaptive_context=require_object(options["adaptive_context"], "context"),
        )

    monkeypatch.setattr(execution, "run_measurement_cell", partial(cell_limit, (limit, markers)))
    monkeypatch.setattr(comparison_execution, "run_job", invoke)
    # Synthetic prefix conformance is not this control's subject; queue/failure replay stays real.
    monkeypatch.setattr(comparison_replay, "verify_result_bundle", lambda _bundle: {})
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        # When: the actual comparison encounters a declared limit inside real run_job.
        report = comparison_execution.run_comparison(store, request)
        directory = store.root / "comparisons/bounded-terminal"
        failure = require_object(report["failure"], "failure")
        attempts = [
            load_json(store.root / str(require_object(row, "attempt")["path"]), "attempt")
            for row in require_array(failure["attempts"], "attempts")
        ]
        # Then: failed work stays partial and previous unscored evidence remains.
        assert failure["error_code"] == code
        assert len(require_array(report["runs"], "runs")) == prefix
        result = require_object(report["result"], "result")
        assert result["complete_frozen_score"] is False
        assert result["failure"] is True
        assert result["scored_run_count"] == 0
        assert report["tuning_freeze"] is None
        assert len(attempts) == prefix + 1
        assert sum(row["status"] == "failed" for row in attempts) == 1
        assert all(store.attempt_is_terminal(str(row["attempt_id"])) for row in attempts)
        assert len(markers) == 1 and load_json(markers[0], "partial")["bound"] == str(limit)
        assert not (markers[0].parent / "raw.json").exists()
        assert report == comparison_replay.comparison_report(store.root, directory)
