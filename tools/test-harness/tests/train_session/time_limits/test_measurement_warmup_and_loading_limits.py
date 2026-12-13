"""Warm-up unsettled, early-stop partial, and launch-anchored loading-deadline boundary tests."""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import pytest
from benchmark_measurement_support import healthy_boundary
from forward_session.support import synthetic_forward_raw, time_budget_parameters
from kamerton_benchmark.forward_session.report import (
    _warmup_failure_reasons as fwd_warm_reasons,
)
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.forward_session.time_budget import Exchange, SessionPlan, TimeBudget
from kamerton_benchmark.forward_session.time_budget_session import derive_session_record
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    require_array,
    require_object,
)
from kamerton_benchmark.ordinary.ordinary_session import SessionState, encode_frame
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.measurement_validation import (
    LABEL_PARTIAL,
    LABEL_WARMUP_DID_NOT_SETTLE,
)
from kamerton_benchmark.publication.wall_observation import (
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
)
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE,
    classify_retry_trigger,
)
from kamerton_benchmark.supervision import worker as worker_mod
from kamerton_benchmark.supervision import worker_session as worker_session_mod
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import TrainExchange, TrainSessionPlan
from kamerton_benchmark.train_session.report import (
    _warmup_failure_reasons as trn_warm_reasons,
)
from kamerton_benchmark.train_session.report import derive_train_session_report
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)
from ordinary_session_test_support import SOURCE_BINDING
from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)
from publication.test_public_result_method_labels import (
    _DEFAULT_DURATIONS,
    _extract_times_from_report,
)

from train_session.test_train_session_policy import valid_train_parameters
from train_session.test_train_session_report import (
    _REPORT_SCHEMA as _TRAIN_REPORT_SCHEMA,
)
from train_session.test_train_session_report import (
    _synthetic_interval,
    _synthetic_raw_point,
)
from train_session.time_limits.test_measurement_limit_boundaries import (
    _NS,
    _ONE_MS_NS,
    _POST_WRITE_POLL,
    _pipe_backed_process,
    _RealSessionConfig,
)

_UNSTABLE_WARM_NS: tuple[int, int] = (1 * _NS, 3 * _NS)
_THREE_INTERVALS = 3


def _real_fwd_record(stage: str, variant: str, group: tuple[int, ...]) -> JsonObject:
    budget = TimeBudget.from_parameters(time_budget_parameters())
    if stage == "calibration":
        plan = SessionPlan("calibration", budget, round_work=1, measured_work=1)
        warm = (
            [Exchange("warm", 1, 2 * _NS) for _ in range(8)]
            if variant == "stable"
            else [Exchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        )
        cal_runs = [Exchange("calibration", 1, 5 * _NS), Exchange("calibration", 2, 10 * _NS)]
        ending = ("policy_complete", variant == "retained_evidence", None)
        return derive_session_record(plan, [*warm, *cal_runs], ending, (_ONE_MS_NS, None))
    plan = SessionPlan("score", budget, round_work=1, measured_work=1, measured_intervals=3)
    measured = [Exchange("measured", 1, duration_ns) for duration_ns in group]
    if variant == "stable":
        warm = [Exchange("warm", 1, 2 * _NS) for _ in range(8)]
        ending = ("policy_complete", False, None)
    elif variant in ("work_allowance", "retained_evidence") and group:
        warm = [Exchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        ending = ("policy_complete", variant == "retained_evidence", None)
    else:
        warm = [Exchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        ending = (variant, False, None)
    return derive_session_record(plan, [*warm, *measured], ending, (_ONE_MS_NS, None))


def _real_trn_record(stage: str, variant: str, group: tuple[int, ...]) -> JsonObject:
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))
    if stage == "calibration":
        plan = TrainSessionPlan("calibration", budget, round_work=1, warm_round_count=6)
        warm = (
            [TrainExchange("warm", 1, 2 * _NS) for _ in range(6)]
            if variant == "stable"
            else [TrainExchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        )
        cal_runs = [TrainExchange("calibration", 1, 10 * _NS)]
        stop = "policy_complete" if variant == "stable" else variant
        outcome = TrainSessionOutcome(stop, None, _ONE_MS_NS, 1, 1, "a" * 64)
        return derive_train_session_record(plan, [*warm, *cal_runs], outcome)
    plan = TrainSessionPlan(
        "score", budget, round_work=1, warm_round_count=6, measured_work=1, measured_intervals=3
    )
    measured = [TrainExchange("measured", 1, duration_ns) for duration_ns in group]
    if variant == "stable":
        warm = [TrainExchange("warm", 1, 2 * _NS) for _ in range(6)]
        stop = "policy_complete"
    elif variant in ("work_allowance", "retained_evidence") and group:
        warm = [TrainExchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        stop = "policy_complete"
    else:
        warm = [TrainExchange("warm", 1, duration_ns) for duration_ns in _UNSTABLE_WARM_NS]
        stop = variant
    outcome = TrainSessionOutcome(stop, None, _ONE_MS_NS, 1, 1, "a" * 64)
    return derive_train_session_record(plan, [*warm, *measured], outcome)


def _wrap_fwd_observation(stage: str, ordinal: int, record: JsonObject) -> JsonObject:
    measured_ns = record.get("measured_duration_ns")
    return {
        "position": {"stage": stage, "ordinal": ordinal},
        "before": healthy_boundary(),
        "after": healthy_boundary(),
        "sample": {
            "sample_id": f"{stage}-{ordinal}",
            "request_id": f"req-{stage}-{ordinal}",
            "stage": stage,
            "ordinal": ordinal,
            "duration_ns": measured_ns if isinstance(measured_ns, int) else 10 * _NS,
            "session_time_budget": record,
            "environment_diagnostics": {
                "poll_count": 1,
                "mains_online_throughout": True,
                "profile_values": ["performance"],
                "profile_assessable": True,
                "sensors": [],
                "sensor_inventory_complete": True,
                "interpretation": "interval_diagnostics_not_temperature_or_clock_gates",
            },
            "preparation_to_ready": observe_wall(10, 50_000_010, SESSION_PREPARATION_BASIS),
            "load_to_ready": observe_wall(20, 50_000_020, SESSION_LOAD_BASIS),
        },
    }


def _export_derived_row(
    monkeypatch: pytest.MonkeyPatch,
    bundle: Path,
    raw: JsonObject,
    report: JsonObject,
    *,
    training: bool,
) -> JsonObject:
    plan_id, profile_id, pub_raw, pub_report = _controlled_bundle_documents(
        root=ROOT, training=training
    )
    session_key = "train_session" if training else "forward_session"
    speed_key = "training_speed" if training else "inference_speed"
    est_key = "interval_estimates_ns_per_step" if training else "interval_estimates_ns_per_forward"
    pub_raw["measurement_parameters"] = raw["measurement_parameters"]
    pub_raw[session_key] = raw[session_key]
    pub_report["measurement_parameters"] = raw["measurement_parameters"]
    pub_report[session_key] = raw[session_key]
    pub_report[speed_key] = report[speed_key]
    pub_report[est_key] = report[est_key]
    pub_report["precision"] = report["precision"]
    pub_report["start_schedule_summary"] = report["start_schedule_summary"]
    pub_report["reason"] = str(report["reason"])
    if training:
        pub_report["plan_id"] = f"cpp-hip-training-{profile_id}"
        _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
        monkeypatch.setattr(
            "kamerton_benchmark.publication.public_rows.export.extract_training_step_times",
            _extract_times_from_report,
        )
        return public_training_result_row(
            TrainingResultRequest(ROOT, bundle, "cpp-hip", profile_id)
        )
    pub_report["scaling_check"] = report["scaling_check"]
    _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
    return public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))


@pytest.mark.parametrize(
    "where", ["score_start_2", "calibration"], ids=["score-start-2", "calibration"]
)
@pytest.mark.parametrize(
    "variant", ["work_allowance", "retained_evidence"], ids=["work-allowance", "retained-evidence"]
)
def test_should_mark_warmup_unsettled_when_session_stops_before_settling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str, where: str
) -> None:
    # Given: forward and training session metadata where warmup stops unsettled.
    fwd_cal = _wrap_fwd_observation(
        "calibration",
        0,
        _real_fwd_record("calibration", variant if where == "calibration" else "stable", ()),
    )
    fwd_intervals: list[JsonValue] = [
        _wrap_fwd_observation(
            "score",
            idx,
            _real_fwd_record(
                "score", variant if (where == "score_start_2" and idx == 1) else "stable", group
            ),
        )
        for idx, group in enumerate(_DEFAULT_DURATIONS)
    ]
    fwd_meta: JsonObject = {
        "outcome": "scored_unqualified",
        "limit_reason": None,
        "calibration": fwd_cal,
        "intervals": fwd_intervals,
    }
    fwd_raw = synthetic_forward_raw(fwd_meta, time_budget_parameters(), SOURCE_BINDING)
    # When: deriving reports, classifying retries, and exporting public rows.
    fwd_report = derive_session_report(fwd_raw, "kamerton.benchmark-cell-report/v1", ())
    fwd_row = _export_derived_row(
        monkeypatch, tmp_path / f"fwd-{variant}-{where}", fwd_raw, fwd_report, training=False
    )
    assert "warmup_unsettled" in str(fwd_report["reason"])
    assert fwd_warm_reasons(fwd_meta, require_fallback=True) == ["warmup_unsettled"]
    assert classify_retry_trigger(fwd_report) == RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE
    assert fwd_row["outcome"] == "preview"
    assert list(
        require_array(require_object(fwd_row["measurements"], "m")["labels"], "labels")
    ) == [LABEL_WARMUP_DID_NOT_SETTLE]

    trn_cal = _synthetic_interval("calibration", 0, 10 * _NS, 1)
    require_object(trn_cal["sample"], "s")["session_time_budget"] = _real_trn_record(
        "calibration", variant if where == "calibration" else "stable", ()
    )
    trn_intervals: list[JsonValue] = []
    for idx, group in enumerate(_DEFAULT_DURATIONS):
        item = _synthetic_interval("score", idx, group[0], 1)
        require_object(item["sample"], "s")["session_time_budget"] = _real_trn_record(
            "score", variant if (where == "score_start_2" and idx == 1) else "stable", group
        )
        trn_intervals.append(item)
    trn_raw = _synthetic_raw_point(trn_cal, trn_intervals, {"W": 1, "R_warm": 6, "N": 1, "L": 9})
    trn_meta = require_object(trn_raw["train_session"], "ts")
    trn_meta["outcome"] = "scored_unqualified"
    trn_meta["limit_reason"] = None
    trn_report = derive_train_session_report(trn_raw, _TRAIN_REPORT_SCHEMA, ())
    trn_row = _export_derived_row(
        monkeypatch, tmp_path / f"trn-{variant}-{where}", trn_raw, trn_report, training=True
    )
    # Then: both forward and training reports retry and export with warmup_did_not_settle.
    assert "warmup_unsettled" in str(trn_report["reason"])
    assert trn_warm_reasons(trn_meta) == ["warmup_unsettled"]
    assert classify_retry_trigger(trn_report) == RETRY_TRIGGER_WARMUP_DID_NOT_SETTLE
    assert trn_row["outcome"] == "preview"
    assert list(
        require_array(require_object(trn_row["measurements"], "m")["labels"], "labels")
    ) == [LABEL_WARMUP_DID_NOT_SETTLE]


@pytest.mark.parametrize(
    "variant", ["work_allowance", "retained_evidence"], ids=["work-allowance", "retained-evidence"]
)
def test_should_export_partial_without_retry_when_start_stops_before_measuring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str
) -> None:
    # Given: forward and training points whose second start stops before measuring.
    fwd_cal = _wrap_fwd_observation("calibration", 0, _real_fwd_record("calibration", "stable", ()))
    fwd_intervals: list[JsonValue] = [
        _wrap_fwd_observation(
            "score", 0, _real_fwd_record("score", "stable", _DEFAULT_DURATIONS[0])
        ),
        _wrap_fwd_observation("score", 1, _real_fwd_record("score", variant, ())),
    ]
    fwd_meta: JsonObject = {
        "outcome": "scored_outside_plan_limits",
        "limit_reason": variant,
        "calibration": fwd_cal,
        "intervals": fwd_intervals,
    }
    fwd_raw = synthetic_forward_raw(fwd_meta, time_budget_parameters(), SOURCE_BINDING)
    # When: deriving reports, checking retry triggers, and exporting public rows.
    fwd_report = derive_session_report(fwd_raw, "kamerton.benchmark-cell-report/v1", ())
    fwd_row = _export_derived_row(
        monkeypatch, tmp_path / f"fwd-stop-{variant}", fwd_raw, fwd_report, training=False
    )
    assert f"limit_{variant}" in str(fwd_report["reason"])
    assert "warmup_unsettled" not in str(fwd_report["reason"])
    assert classify_retry_trigger(fwd_report) is None
    fwd_m = require_object(fwd_row["measurements"], "m")
    assert fwd_row["outcome"] == "preview" and fwd_m["repeat_count"] == _THREE_INTERVALS
    assert list(require_array(fwd_m["labels"], "labels")) == [LABEL_PARTIAL]
    assert require_object(fwd_m["check_note"], "n")["stop_limit"] == variant

    trn_cal = _synthetic_interval("calibration", 0, 10 * _NS, 1)
    require_object(trn_cal["sample"], "s")["session_time_budget"] = _real_trn_record(
        "calibration", "stable", ()
    )
    start0 = _synthetic_interval("score", 0, _DEFAULT_DURATIONS[0][0], 1)
    require_object(start0["sample"], "s")["session_time_budget"] = _real_trn_record(
        "score", "stable", _DEFAULT_DURATIONS[0]
    )
    start1 = _synthetic_interval("score", 1, 10 * _NS, 1)
    require_object(start1["sample"], "s")["session_time_budget"] = _real_trn_record(
        "score", variant, ()
    )
    trn_raw = _synthetic_raw_point(trn_cal, [start0, start1], {"W": 1, "R_warm": 6, "N": 1, "L": 9})
    trn_meta = require_object(trn_raw["train_session"], "ts")
    trn_meta["outcome"] = "scored_outside_plan_limits"
    trn_meta["limit_reason"] = variant
    trn_report = derive_train_session_report(trn_raw, _TRAIN_REPORT_SCHEMA, ())
    trn_row = _export_derived_row(
        monkeypatch, tmp_path / f"trn-stop-{variant}", trn_raw, trn_report, training=True
    )
    # Then: both export partial preview rows with the stop limit and no retry trigger.
    assert f"limit_{variant}" in str(trn_report["reason"])
    assert "warmup_unsettled" not in str(trn_report["reason"])
    assert classify_retry_trigger(trn_report) is None
    trn_m = require_object(trn_row["measurements"], "m")
    assert trn_row["outcome"] == "preview" and trn_m["repeat_count"] == _THREE_INTERVALS
    assert list(require_array(trn_m["labels"], "labels")) == [LABEL_PARTIAL]
    assert require_object(trn_m["check_note"], "n")["stop_limit"] == variant


def _patch_real_worker_clock(monkeypatch: pytest.MonkeyPatch, now_ns: list[int]) -> None:
    def _mono() -> float:
        return now_ns[0] / _NS

    def _perf_ns() -> int:
        return now_ns[0]

    monkeypatch.setattr(time, "monotonic", _mono)
    monkeypatch.setattr(time, "perf_counter_ns", _perf_ns)
    monkeypatch.setattr(worker_session_mod, "_descendants_of", lambda _pid: set())
    monkeypatch.setattr(worker_session_mod, "reap_process", lambda *_a, **_kw: None)
    monkeypatch.setattr(worker_session_mod, "read_engine_tree", lambda _pid: None)


def _ready_frame(active: worker_session_mod.ActiveSession, session_id: str) -> bytes:
    return encode_frame(
        canonical_json_bytes(
            {
                "kind": "ready",
                "sequence": 0,
                "session_id": session_id,
                "initial_request_sha256": active.state.request_sha256,
                "source_binding": active.state.source_binding,
                "session_work_limit": 64,
            }
        )
    )


def _real_open_request(
    session_id: str, *, load_timeout_ms: int, point_deadline_ns: int, post_ready_s: int
) -> JsonObject:
    return {
        "kind": "session",
        "command": "open",
        "work_directory": "sample",
        "operation": "forward",
        "timeout_milliseconds": load_timeout_ms,
        "session_timeout_milliseconds": post_ready_s * 1000,
        "answer_wait_limit_milliseconds": 3_600_000,
        "session_work_limit": 64,
        "session_id": session_id,
        "engine_id": "dotnet_educational",
        "source_binding": {"engine": "fake"},
        "source_binding_reference": {"path": "source-binding.json", "sha256": "a" * 64},
        "observe_utilization": False,
        "stream_states": False,
        "finish_rule": "positive_prefix",
        "point_deadline_monotonic_ns": point_deadline_ns,
    }


def _session_state_for(session_id: str) -> tuple[bytes, SessionState]:
    payload = canonical_json_bytes({"verb": "forward", "work_count": 64})
    state = SessionState.for_request(
        payload,
        session_id,
        {"engine": "fake"},
        64,
        positive_prefix=True,
    )
    return payload, state


def _open_real_active_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    now_ns: list[int],
    proc: SimpleNamespace,
    config: _RealSessionConfig,
) -> tuple[worker_session_mod.ActiveSession, int]:
    work_dir = tmp_path / "sample"
    work_dir.mkdir(exist_ok=True)
    req_payload, state = _session_state_for(config.session_id)

    def _fake_prepare(*_args: object) -> tuple[object, SessionState, dict[str, str], JsonObject]:
        now_ns[0] += int(config.prep_s * _NS)
        plan = SimpleNamespace(request=SimpleNamespace(payload=req_payload))
        return plan, state, {}, {}

    def _fake_spawn(*_args: object, **_kw: object) -> tuple[object, None, int]:
        launch_ns = now_ns[0]
        now_ns[0] += int(config.spawn_bookkeeping_s * _NS)
        return proc, None, launch_ns

    monkeypatch.setattr(worker_mod, "_prepare_session_state", _fake_prepare)
    monkeypatch.setattr(worker_mod, "authenticated_shell_launch", lambda *_a: nullcontext(None))
    monkeypatch.setattr(worker_mod, "has_exclusive_gpu_lease", lambda: False)
    monkeypatch.setattr(
        worker_mod,
        "UtilizationSampler",
        lambda **_kw: SimpleNamespace(poll=lambda: None, finish=lambda: None),
    )
    monkeypatch.setattr(
        worker_mod, "MemorySampler", lambda **_kw: SimpleNamespace(poll=lambda *_a: None)
    )
    monkeypatch.setattr(worker_mod, "_start_engine_process", _fake_spawn)
    open_req = _real_open_request(
        config.session_id,
        load_timeout_ms=config.load_timeout_s * 1000,
        point_deadline_ns=int(config.point_deadline_s * _NS),
        post_ready_s=config.post_ready_s,
    )
    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    active = worker_mod._start_ordinary_session(0, bundle_fd, open_req, "a" * 64)
    return active, bundle_fd


class _LoadingCase(NamedTuple):
    ready_at_ns: int
    prep_s: float
    bookkeeping_s: float
    point_deadline_s: float
    expected_error: str | None


_LOADING_BOUNDARY_CASES = [
    pytest.param(
        _LoadingCase(700 * _NS - 1, 30.0, 10.0, 5500.0, None),
        id="1ns-before-600s-from-launch-with-bookkeeping",
    ),
    pytest.param(
        _LoadingCase(700 * _NS, 30.0, 10.0, 5500.0, "BENCH_SESSION_TIMEOUT"),
        id="at-600s-from-launch-with-bookkeeping",
    ),
    pytest.param(
        _LoadingCase(705 * _NS, 30.0, 10.0, 5500.0, "BENCH_SESSION_TIMEOUT"),
        id="after-600s-within-bookkeeping",
    ),
    pytest.param(
        _LoadingCase(1000 * _NS - 1, 330.0, 0.0, 5470.0, None),
        id="1ns-before-600s-after-330s-prelaunch-prep",
    ),
    pytest.param(
        _LoadingCase(1000 * _NS, 330.0, 0.0, 5470.0, "BENCH_SESSION_TIMEOUT"),
        id="at-600s-after-330s-prelaunch-prep",
    ),
    pytest.param(
        _LoadingCase(500 * _NS, 30.0, 10.0, 500.0, "BENCH_POINT_WALL_LIMIT"),
        id="hard-outer-point-limit-wins",
    ),
]


@pytest.mark.parametrize(
    "case",
    _LOADING_BOUNDARY_CASES,
    ids=[
        "1ns-before-600s-from-launch-with-bookkeeping",
        "at-600s-from-launch-with-bookkeeping",
        "after-600s-within-bookkeeping",
        "1ns-before-600s-after-330s-prelaunch-prep",
        "at-600s-after-330s-prelaunch-prep",
        "hard-outer-point-limit-wins",
    ],
)
def test_should_anchor_loading_deadline_to_launch_when_opening_real_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _LoadingCase,
) -> None:
    # Given: a real worker session opening with prep, bookkeeping, and outer point deadlines.
    now_ns = [70 * _NS]
    _patch_real_worker_clock(monkeypatch, now_ns)
    session_id = "0" * 32
    expected_deadline_s = 70.0 + case.prep_s + 600.0
    with _pipe_backed_process() as (proc, _in_r, out_w):
        active, bundle_fd = _open_real_active_session(
            tmp_path,
            monkeypatch,
            now_ns,
            proc,
            _RealSessionConfig(session_id, case.prep_s, case.bookkeeping_s, case.point_deadline_s),
        )
        ready_frame = _ready_frame(active, session_id)
        try:
            assert active.pipe.deadline == expected_deadline_s
            assert active.pipe.point_deadline == case.point_deadline_s
            polls = [0]
            orig_poll = active.pipe.poll

            def _deliver_ready() -> None:
                orig_poll()
                polls[0] += 1
                if polls[0] == _POST_WRITE_POLL:
                    now_ns[0] = case.ready_at_ns
                    os.write(out_w, ready_frame)

            active.pipe.poll = _deliver_ready
            # When: starting the session and delivering the ready frame at the boundary timestamp.
            # Then: deadlines match exactly and ready succeeds only before the limit.
            if case.expected_error is None:
                ack = active.start(600.0)
                assert ack["kind"] == "session_ack"
            else:
                with pytest.raises(BenchmarkError) as caught:
                    active.start(600.0)
                assert caught.value.code == case.expected_error
        finally:
            active.pipe.close()
            active.resources.cleanup.close()
            os.close(bundle_fd)
