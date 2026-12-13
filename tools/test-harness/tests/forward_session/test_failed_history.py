"""Failed session custody keeps forward counts rather than inventing training pairs."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.adaptive.adaptive_checkpoints import checkpoint_writer
from kamerton_benchmark.adaptive.adaptive_history import prior_measurements, retain_history
from kamerton_benchmark.adaptive.adaptive_history_replay import verify_history
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_inference_inputs import (
    MAXIMUM_SESSION_FORWARD_COUNT,
)
from kamerton_benchmark.storage.store import FileStore


@pytest.mark.parametrize(
    ("event", "counts", "accepted"),
    (
        pytest.param(
            "calibration-started",
            {
                "session_work_limit": MAXIMUM_SESSION_FORWARD_COUNT,
                "warm_round_work_count": None,
                "measured_work_count": None,
            },
            True,
            id="time-budget-calibration",
        ),
        pytest.param(
            "score-started",
            {
                "session_work_limit": 212992,
                "warm_round_work_count": 2048,
                "measured_work_count": 4096,
            },
            True,
            id="time-budget-score",
        ),
        pytest.param(
            "score-started",
            {"session_work_limit": 100, "warm_round_work_count": 50, "measured_work_count": 51},
            False,
            id="exceeds-allowance",
        ),
        pytest.param(
            "score-started",
            {"session_work_limit": 100, "warm_round_work_count": None, "measured_work_count": None},
            False,
            id="score-cannot-use-calibration-nulls",
        ),
        pytest.param(
            "calibration-started",
            {"session_work_limit": 100, "warm_round_work_count": None, "measured_work_count": None},
            False,
            id="calibration-safety-bound",
        ),
        pytest.param(
            "score-started",
            {"unknown_count": 1},
            False,
            id="unknown-count-shape",
        ),
    ),
)
def test_should_replay_only_valid_counts_when_a_failed_attempt_is_retained(
    tmp_path: Path, event: str, counts: JsonObject, accepted: bool
) -> None:
    # Given: real create-once checkpoint custody from an unpublished failed attempt.
    store = FileStore(tmp_path / "store")
    try:
        context = cast(
            MeasurementContext,
            SimpleNamespace(
                store=store,
                bundle=store.create_work_directory("job-failed", "cell-forward"),
                expected={
                    "result_identity": "a" * 64,
                    "job_id": "job-failed",
                    "cell_id": "cell-forward",
                },
                attempt_id="attempt-failed",
                adaptive_context=None,
            ),
        )
        writer = checkpoint_writer(context, "c" * 64, {}, 1)
        writer.write(event, {"counts": counts})
        history = prior_measurements(store, "c" * 64)
        retain_history(history)
        before = {path: path.read_bytes() for path in store.attempts_path.rglob("*.json")}
        # When: ordinary replay authenticates the failed predecessor, without an engine launch.
        if accepted:
            verify_history(store.root, history, "c" * 64)
            record = require_object(history[0], "history")
            assert record["counts"] == counts
            assert record["outcome"] == "failed_ordinary_attempt"
            assert require_object(record["score_summary"], "summary")["measurement_claim"] == "none"
        else:
            with pytest.raises(BenchmarkError):
                verify_history(store.root, history, "c" * 64)
        # Then: neither accepted history nor refusal rewrites any checkpoint.
        assert all(path.read_bytes() == payload for path, payload in before.items())
    finally:
        store.close()
