"""Forward time-budget points with synthetic records, not native timing or speed evidence."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.forward_session import time_budget_collection
from kamerton_benchmark.forward_session.parameters import supplemental_work
from kamerton_benchmark.forward_session.time_budget import (
    SESSION_FORWARD_SAFETY_BOUND,
    TIME_BUDGET_POLICY,
    TimeBudget,
    scored_allowance,
)
from kamerton_benchmark.forward_session.time_budget_collection import TimeBudgetCollector
from kamerton_benchmark.jsonio import JsonObject, JsonValue, require_array, require_object
from kamerton_benchmark.measurement import measurement_samples
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.storage.store import FileStore

from ..support import time_budget_parameters
from ..test_collection import _context
from ..test_sample_identity import _SCOPE, _queued_context

_ROUND_WORK = 128
_MEASURED_WORK = 1024
_FASTEST_ROUND_NS = 100_000_000


def _record(
    stage: str,
    *,
    warm_end: str = "stable",
    calibrated: int | None = None,
    overrun: str | None = None,
    intervals_ns: list[int] | None = None,
) -> JsonObject:
    durations = (
        [1_000_000_000, 1_000_000_000, 1_000_000_000]
        if intervals_ns is None and stage == "score"
        else list(intervals_ns or [])
    )
    stop = (
        overrun
        if overrun is not None
        else ("policy_complete" if calibrated is not None or stage == "score" else "work_allowance")
    )
    return {
        "over_time_budget": overrun,
        "stage": stage,
        "warm_round_work_count": _ROUND_WORK,
        "calibrated_work_count": calibrated,
        "fastest_round_ns": _FASTEST_ROUND_NS,
        "warm_end": warm_end,
        "stop": stop,
        "measured_duration_ns": durations[0] if durations else None,
        "measured_intervals_ns": list[JsonValue](durations),
        "measured_interval_count": len(durations),
        # No calibration doubling, so the scaling check is not assessed here.
        "runs": [],
    }


def _collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, records: dict[str, JsonObject], *, room: bool
) -> tuple[JsonObject, list[JsonObject]]:
    calls: list[JsonObject] = []
    monkeypatch.setattr(TimeBudgetCollector, "_room_for_session", lambda *_args: room)
    monkeypatch.setattr(
        TimeBudgetCollector, "_reserve", lambda *_args: {"file_count": 0, "byte_count": 0}
    )
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store, time_budget_parameters())

        def execute(
            current: MeasurementContext, _scope: JsonObject, position: JsonObject, count: int
        ) -> JsonObject:
            invocation = require_object(current.adaptive_context, "invocation")
            calls.append({**invocation, "declared": count, "position": position})
            # Every session of a stage returns that stage's one synthetic record.
            return {"session_time_budget": records[f"{invocation['stage']}-0"]}

        collector = TimeBudgetCollector(context, {}, execute, lambda *_args: healthy_boundary())
        result = collector.collect()
    return require_object(result["forward_session"], "metadata"), calls


def test_should_score_three_starts_of_three_intervals_when_calibration_and_warm_ups_are_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: A stable calibration that froze W and N, and 3 stable scored starts of 3 intervals.
    records = {
        "calibration-0": _record("calibration", calibrated=_MEASURED_WORK),
        "score-0": _record("score"),
    }
    # When: The point runs.
    metadata, calls = _collect(tmp_path, monkeypatch, records, room=True)
    # Then: One calibration at the safety bound, then 3 starts at the 3-interval allowance.
    budget = TimeBudget.from_parameters(time_budget_parameters())
    allowance = scored_allowance(
        (_ROUND_WORK, _MEASURED_WORK, 1), _FASTEST_ROUND_NS, budget, measured_intervals=3
    )
    assert calls[0]["declared"] == SESSION_FORWARD_SAFETY_BOUND
    assert calls[0]["position"] == {"stage": "calibration", "ordinal": 0}
    assert [call["declared"] for call in calls[1:]] == [allowance["session_work_limit"]] * 3
    assert all("procedure_status" not in call for call in calls)
    assert metadata["outcome"] == "scored" and metadata["limit_reason"] is None
    assert len(require_array(metadata["intervals"], "intervals")) == budget.starts_per_point


def test_should_label_the_point_unqualified_when_one_warm_up_was_not_stable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Calibration was not stable at its maximum but still froze N.
    records = {
        "calibration-0": _record(
            "calibration", warm_end="not_stable_at_maximum", calibrated=_MEASURED_WORK
        ),
        "score-0": _record("score"),
    }
    # When: The point runs.
    metadata, calls = _collect(tmp_path, monkeypatch, records, room=True)
    # Then: All 3 scored starts are kept and timed, and the point is scored_unqualified.
    assert len(calls) == 1 + 3
    assert metadata["outcome"] == "scored_unqualified"


def test_should_record_incomplete_calibration_when_no_count_reached_the_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The calibration session stopped at its work allowance before reaching the target.
    records = {"calibration-0": _record("calibration")}
    # When: The point runs.
    metadata, calls = _collect(tmp_path, monkeypatch, records, room=True)
    # Then: No invented N and no scored session; the session's own limit is the reason.
    assert len(calls) == 1
    assert metadata["frozen"] is None and metadata["scored_set_started"] is False
    assert metadata["outcome"] == "unmeasurable_within_plan_limits"
    assert metadata["limit_reason"] == "work_allowance"


def test_should_refuse_to_start_a_session_when_evidence_room_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: No room for even the calibration session's minimal sequence.
    records = {"calibration-0": _record("calibration", calibrated=_MEASURED_WORK)}
    # When: The point runs.
    metadata, calls = _collect(tmp_path, monkeypatch, records, room=False)
    # Then: Nothing starts and the reason is recorded, never a silent stop.
    assert calls == []
    assert metadata["limit_reason"] == "retained_evidence"
    assert metadata["outcome"] == "unmeasurable_within_plan_limits"


def test_should_declare_a_positive_prefix_when_correctness_sessions_run(
    tmp_path: Path,
) -> None:
    # Given: The untimed twin of a pilot plan.
    calls: list[JsonObject] = []
    with closing(FileStore(tmp_path / "state")) as store:
        context = _context(store, time_budget_parameters())

        def execute(
            current: MeasurementContext, _scope: JsonObject, position: JsonObject, count: int
        ) -> JsonObject:
            calls.append({"context": current.adaptive_context, "count": count, **position})
            return {}

        # When: The correctness observations are collected.
        result = time_budget_collection.collect_time_budget_correctness(context, {}, execute)
    # Then: Two sessions each declare two forwards, so FINISH after one is an early FINISH.
    assert [call["count"] for call in calls] == [2, 2]
    assert require_object(result["forward_session"], "metadata")["work_count"] == 1


def test_should_keep_partial_intervals_when_scored_run_budget_stops_a_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Start 0 completes 3 intervals totaling 650 s (>= 600 s scored-run budget).
    records = {
        "calibration-0": _record("calibration", calibrated=_MEASURED_WORK),
        "score-0": _record(
            "score",
            intervals_ns=[220_000_000_000, 220_000_000_000, 210_000_000_000],
        ),
    }
    # When: The point runs.
    metadata, calls = _collect(tmp_path, monkeypatch, records, room=True)
    # Then: Calibration and start 0 ran; start 1 did not launch and the 3 intervals stay partial.
    assert len(calls) == 1 + 1
    assert metadata["limit_reason"] == "scored_run_budget_seconds"
    assert metadata["outcome"] == "scored_outside_plan_limits"


@pytest.mark.parametrize(
    ("cycle", "measured", "expected"),
    [
        pytest.param(1, 1024, 1024, id="measured-count"),
        pytest.param(3, 2, 3, id="at-least-the-cycle"),
        pytest.param(1, 50_000, 4096, id="single-request-limit"),
    ],
)
def test_should_size_the_memory_request_when_a_pilot_point_froze_its_count(
    cycle: int, measured: int, expected: int
) -> None:
    # Given: A pilot point with frozen N and a K-input cycle.
    parameters = time_budget_parameters()
    parameters["inference_cycle_length"] = cycle
    observations: JsonObject = {
        "forward_session": {
            "policy": "session_time_budget",
            "frozen": {"counts": {"measured_work_count": measured}},
        }
    }
    # When: The post-timing memory request is sized.
    count = supplemental_work(parameters, observations)
    # Then: An ordinary single request of N forwards, at least K and at most 4096.
    assert count == expected


def test_should_carry_the_session_record_when_a_real_sample_is_assembled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: The real sample assembly and session dispatch, with bounded fixtures standing in
    # for request preparation, the engine session, loss and artifact inventory.
    record: JsonObject = {"completed_total_work": 5, "measured_duration_ns": 7}
    response: JsonObject = {
        "status": "succeeded",
        "exit_code": 0,
        "duration_ns": 7,
        "timing_scope": SESSION_TIMING_SCOPE,
        "utilization": {},
        "session_time_budget": record,
        "session_context": {"policy": TIME_BUDGET_POLICY},
        "session_empty": {},
        "preparation_to_ready": {},
    }
    for name, value in {
        "prepare_measurement_sample": lambda *_args: {"expected_outputs": []},
        "run_time_budget_sample": lambda *_args, **_options: response,
        "require_bound_observations": lambda *_args: None,
        "observed_invocation": lambda *_args: {},
        "_record_output_loss": lambda *_args: None,
        "retain_payload_records": lambda *_args: None,
        "sample_artifact_records": lambda *_args: [],
        "verify_consumed_outputs": lambda *_args, **_options: None,
        "execution_fingerprint": lambda *_args: "TEST_ONLY",
        "load_json": lambda *_args, **_options: {},
        "records_only": lambda *_args: False,
    }.items():
        monkeypatch.setattr(measurement_samples, name, value)
    with closing(FileStore(tmp_path / "state")) as store:
        context = _queued_context(tmp_path, store, "score")
        context = replace(
            context,
            plan=replace(context.plan, measurement_parameters=time_budget_parameters()),
            adaptive_context={"policy": TIME_BUDGET_POLICY},
        )
        # When: One pilot session sample is assembled through the production owner.
        sample = measurement_samples.run_measurement_sample(
            context,
            {**_SCOPE, **context.expected},
            {"stage": "score", "ordinal": 0},
            5,
            measure=True,
        )
    # Then: The collector's session record survives the assembly seam.
    assert sample["session_time_budget"] == record
