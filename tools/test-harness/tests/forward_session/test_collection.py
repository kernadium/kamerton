"""Forward collector custody with synthetic callbacks, not native or timing evidence."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.adaptive.adaptive_checkpoints import checkpoint_history_record
from kamerton_benchmark.forward_session.parameters import SESSION_TIMING_SCOPE
from kamerton_benchmark.forward_session.time_budget_collection import (
    TimeBudgetCollector,
    collect_time_budget_correctness,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.publication.wall_observation import (
    SESSION_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    ObservedSessionError,
    capture_session_load,
    observe_wall,
)
from kamerton_benchmark.results.execution import fail_attempt
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_evidence import (
    EXCHANGE_INDEX,
    ExchangeBytes,
    stderr_reference,
)
from kamerton_benchmark.supervision.worker import WorkerClient
from ordinary_session_test_support import SOURCE_BINDING, retain_exchanges

from .support import time_budget_parameters


def _context(store: FileStore, measurement: JsonObject | None = None) -> MeasurementContext:
    return MeasurementContext(
        root=store.root,
        store=store,
        bundle=store.create_work_directory("job-synthetic", "cell-synthetic"),
        plan=cast(
            BenchmarkPlan,
            SimpleNamespace(
                measurement_parameters=time_budget_parameters()
                if measurement is None
                else measurement,
                report_kind="benchmark",
            ),
        ),
        cell=cast(
            BenchmarkCell,
            SimpleNamespace(
                requested_execution={},
                timeout_seconds=5,
                cell_id="cell-synthetic",
                engine_id="TEST_ONLY_ENGINE",
                profile_id="TEST_ONLY_NETWORK",
            ),
        ),
        profile={},
        expected={
            "result_identity": "a" * 64,
            "job_id": "job-synthetic",
            "cell_id": "cell-synthetic",
        },
        binding={
            **SOURCE_BINDING,
            "executable_sha256": "b" * 64,
            "build_outputs": [],
            "runtime_inputs": [],
        },
        lock={"device": 1, "inode": 2},
        worker=cast(WorkerClient, None),
        attempt_id="attempt-parent.cell-synthetic",
        session_start=healthy_boundary(),
    )


def test_should_preserve_session_scope_when_failed_attempt_history_is_recorded() -> None:
    # Given: A session interval failed after its durable score-start marker.
    marker: JsonObject = {
        "result_identity": "a",
        "attempt_id": "b",
        "scope_sha256": "c",
        "counts": {
            "session_work_limit": 212992,
            "warm_round_work_count": 2048,
            "measured_work_count": 4096,
        },
        "scored_set_started": True,
        "change_identities": {},
        "queue_revision": 1,
    }
    # When: The existing failed-attempt owner emits its unqualified summary.
    record = checkpoint_history_record(marker, {})
    # Then: It keeps the forward-session timing label.
    assert (
        require_object(record["score_summary"], "summary")["timing_scope"] == SESSION_TIMING_SCOPE
    )


def _retained_session_sample(
    context: MeasurementContext,
    position: JsonObject,
    index: int,
) -> tuple[JsonObject, JsonObject, list[JsonValue]]:
    """Author exact diagnostic custody for a synthetic callback, not native/timing evidence."""
    store, bundle = context.store, context.bundle
    directory = bundle / "samples" / f"sample-control-{index}"
    request: JsonObject = {"request_id": f"request-control-{index}"}
    store.create_once_json(directory / "request.json", request)
    ready: JsonObject = {
        "duration_ns": 70,
        "preparation_wall_observation": observe_wall(10, 100, SESSION_PREPARATION_BASIS),
        "load_wall_observation": observe_wall(20, 100, SESSION_LOAD_BASIS),
        "wall_observation": observe_wall(30, 100, SESSION_BASIS),
        "session_binding": {
            "session_id": f"{index:032x}",
            "initial_request_sha256": sha256_bytes(canonical_json_bytes(request)),
        },
    }
    retain_exchanges(
        directory,
        [
            (
                ExchangeBytes(
                    b"TEST_ONLY_AUTHORED_OPEN_FRAME", b"TEST_ONLY_AUTHORED_READY_FRAME", b""
                ),
                {**ready, "stderr": stderr_reference(b"")},
            )
        ],
    )
    store.create_once_json(directory / "source-binding.json", SOURCE_BINDING)
    captured = capture_session_load(store.root, bundle, directory)
    assert captured is not None
    observation, evidence = captured
    observation.update(
        **position,
        job_id="job-synthetic",
        cell_id="cell-synthetic",
        cell_attempt_id="attempt-parent.cell-synthetic",
        engine_id="TEST_ONLY_ENGINE",
        profile_id="TEST_ONLY_NETWORK",
        requested_execution={},
    )
    return (
        {
            **position,
            "sample_id": directory.name,
            "request_id": request["request_id"],
            "load_to_ready": ready["load_wall_observation"],
            "duration_ns": 1_000_000_000,
            "session_stability": {"stable_at_frozen_warm": True},
        },
        observation,
        evidence,
    )


@pytest.mark.parametrize(
    "case",
    [("score", 1), ("score", 3), ("correctness", 1)],
    ids=["calibration-prefix", "calibration-and-score-prefix", "correctness-prefix"],
)
@pytest.mark.parametrize(
    "fault",
    [None, "load", "missing", "sample_id"],
    ids=["intact", "changed-prefix-load", "missing-prefix-load", "nonleaf-sample-id"],
)
@pytest.mark.parametrize(
    "pre_ready", [False, True], ids=["failed-after-ready", "failed-before-ready"]
)
def test_should_prepend_only_owned_completed_loads_when_a_later_session_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: tuple[str, int],
    fault: str | None,
    pre_ready: bool,
) -> None:
    # Given: an owned finite collector and authored session custody, with no native execution.
    mode, failed_index = case
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store)
        if mode == "correctness":
            context = replace(
                context,
                plan=cast(
                    BenchmarkPlan,
                    SimpleNamespace(
                        measurement_parameters=time_budget_parameters(), report_kind="correctness"
                    ),
                ),
            )
        store.create_once_json(context.bundle / "binding.json", SOURCE_BINDING)
        store.create_once_json(context.bundle / "plan.json", {"TEST_ONLY_AUTHORED": True})
        monkeypatch.setattr(TimeBudgetCollector, "_room_for_session", lambda *_args: True)
        monkeypatch.setattr(
            TimeBudgetCollector, "_reserve", lambda *_args: {"file_count": 0, "byte_count": 0}
        )
        calls: list[JsonObject] = []
        failures: list[BenchmarkError] = []

        def execute(
            current: MeasurementContext, _scope: JsonObject, position: JsonObject, _count: int
        ) -> JsonObject:
            index = len(calls)
            if index == failed_index and pre_ready:
                original = BenchmarkError("TEST_ONLY_ENGINE_FAILURE", "unchanged ordinary failure")
                failures.append(original)
                raise original
            sample, observation, evidence = _retained_session_sample(current, position, index)
            calls.append(sample)
            if index == failed_index:
                original = BenchmarkError("TEST_ONLY_ENGINE_FAILURE", "unchanged ordinary failure")
                failure = ObservedSessionError(original, [observation], evidence)
                failures.append(failure)
                raise failure from original
            sample["session_time_budget"] = {
                "stage": "calibration" if index == 0 else "score",
                "warm_round_work_count": 128,
                "calibrated_work_count": 1024 if index == 0 else None,
                "fastest_round_ns": 100_000_000,
                "warm_end": "stable",
                "stop": "policy_complete",
                "over_time_budget": None,
                "measured_duration_ns": 1_000_000_000 if index else None,
            }
            if index == 0 and fault is not None:
                if fault == "missing":
                    del sample["load_to_ready"]
                else:
                    sample["load_to_ready" if fault == "load" else "sample_id"] = (
                        {} if fault == "load" else "../unrelated"
                    )
            return sample

        # When: a later calibration/score/correctness session fails after completed sessions.
        with pytest.raises(BenchmarkError) as caught:
            if mode == "correctness":
                collect_time_budget_correctness(context, {}, execute)
            else:
                TimeBudgetCollector(
                    context, {}, execute, lambda *_args: healthy_boundary()
                ).collect()
        # Then: intact prefixes precede the same original failure; corrupted ownership refuses.
        if fault is not None:
            assert caught.value.code in {"BENCH_SESSION_REPLAY", "BENCH_PATH"}
            return
        _verify_owned_prefix(context, caught.value, calls, failures[0], pre_ready)


def _verify_owned_prefix(
    context: MeasurementContext,
    error: BenchmarkError,
    calls: list[JsonObject],
    original: BenchmarkError,
    pre_ready: bool,
) -> None:
    """Verify original failure semantics, ordered custody and the actual terminal projection."""
    if pre_ready:
        assert error.__cause__ is original
    else:
        assert error is original
    assert str(error) == "unchanged ordinary failure"
    assert isinstance(error, ObservedSessionError)
    assert error.failing_load_recorded is (not pre_ready)
    assert [row["sample_id"] for row in error.observations] == [
        sample["sample_id"] for sample in calls
    ]
    assert [(row["stage"], row["ordinal"]) for row in error.observations] == [
        (sample["stage"], sample["ordinal"]) for sample in calls
    ]
    error.verify(context.store.root, "job-synthetic", "attempt-parent")
    if pre_ready:
        missing_ready = context.bundle / "samples" / f"sample-control-{len(calls)}" / EXCHANGE_INDEX
        assert not missing_ready.exists()
    terminals: list[JsonObject] = []

    def finish(job_id: str, attempt_id: str, record: JsonObject) -> JsonObject:
        assert (job_id, attempt_id) == ("job-synthetic", "attempt-parent")
        terminals.append(record)
        return record

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(context.store, "finish_attempt", finish)
        fail_attempt(context.store, "job-synthetic", "attempt-parent", error, [])
    terminal = terminals[0]
    assert terminal["status"] == "failed" and terminal["error_code"] == error.code
    assert terminal["load_to_ready"] == error.observations
    assert terminal.get("failing_session_load") == (
        {"status": "not_recorded"} if pre_ready else None
    )


@pytest.mark.parametrize(
    "kind", ["benchmark", "correctness"], ids=["first-calibration", "first-correctness"]
)
def test_should_keep_original_error_when_first_session_fails_before_ready(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
) -> None:
    # Given: an admitted collector with no completed session or observed READY.
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store)
        context = replace(
            context,
            plan=cast(
                BenchmarkPlan,
                SimpleNamespace(measurement_parameters=time_budget_parameters(), report_kind=kind),
            ),
        )
        monkeypatch.setattr(TimeBudgetCollector, "_room_for_session", lambda *_args: True)
        monkeypatch.setattr(
            TimeBudgetCollector, "_reserve", lambda *_args: {"file_count": 0, "byte_count": 0}
        )
        original = BenchmarkError("TEST_ONLY_BEFORE_READY", "original first-session failure")

        def fail(*_arguments: object) -> JsonObject:
            raise original

        # When: the first ordinary invocation fails before any READY can be recorded.
        with pytest.raises(BenchmarkError) as caught:
            if kind == "correctness":
                collect_time_budget_correctness(context, {}, fail)
            else:
                TimeBudgetCollector(context, {}, fail, lambda *_args: healthy_boundary()).collect()
        # Then: no wrapper or session duration is invented in the absence of actual evidence.
        assert caught.value is original
        assert not (context.bundle / "samples").exists()
