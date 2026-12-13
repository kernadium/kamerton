"""Deterministic fake-clock boundary tests for every benchmark measurement limit."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple, cast

import pytest
from kamerton_benchmark.forward_session.time_budget import Exchange, SessionPlan, TimeBudget
from kamerton_benchmark.forward_session.time_budget_session import SessionLimits, policy_step
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, load_json
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.ordinary.ordinary_session import encode_frame
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient
from kamerton_benchmark.supervision.session_io import SessionPipe
from kamerton_benchmark.time_budget.measurement_selection import (
    forward_session_parameters,
    train_session_parameters,
)
from kamerton_benchmark.time_budget.time_budget_core import (
    MAXIMUM_WARM_ROUNDS,
    evaluate_warm_stop,
    remaining_point_ms,
)
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionLimits,
    TrainSessionPlan,
    train_policy_step,
)
from kamerton_benchmark.train_session.session_limits import (
    FinishSessionSpec,
    StepDispatchSpec,
    finish_or_stop_session,
    run_one_step,
)
from meas_policy_test_support import (
    STANDARD_FORWARD_TIME_BUDGET,
    STANDARD_SAMPLING,
    STANDARD_TRAIN_TIME_BUDGET,
    synthetic_meas_normative,
)

from train_session.test_train_session_policy import valid_train_parameters

_NS = 1_000_000_000
_ONE_NS_S = 1e-9
_ONE_MS_NS = 1_000_000
_FORWARD_SCORED_LIMIT_S = 600
_TRAIN_SCORED_LIMIT_S = 900
_SINGLE_STEP_LIMIT_S = 3600
_FORWARD_SCORED_LIMIT_NS = _FORWARD_SCORED_LIMIT_S * _NS
_TRAIN_SCORED_LIMIT_NS = _TRAIN_SCORED_LIMIT_S * _NS
_WARMUP_CAP_NS = 600 * _NS
_WARMUP_MIN_NS = 2 * _NS
_WARMUP_MAX_NS = 30 * _NS
_OUTER_POINT_LIMIT_S = 5400
_OUTER_POINT_LIMIT_NS = _OUTER_POINT_LIMIT_S * _NS
_POST_WRITE_POLL = 2
_CONTROLLER_READ_ADVANCE = 3
_POST_ACK_CLOCK_READ = 6
_WARM_ROUNDS_FOR_STABLE = 3
_EXPECTED_FORWARD_TRACE_LEN = 7


class _RealSessionConfig(NamedTuple):
    session_id: str
    prep_s: float
    spawn_bookkeeping_s: float
    point_deadline_s: float
    load_timeout_s: int = 600
    post_ready_s: int = 1800


class _PipeBoundaryCase(NamedTuple):
    limit_s: float
    start_offset_s: float
    ignore_session_deadline: bool
    point_limit_s: float | None
    expected_code: str


def _standard_forward_budget() -> TimeBudget:
    params: JsonObject = {
        "sampling": dict(STANDARD_SAMPLING),
        "session_time_budget": {**STANDARD_FORWARD_TIME_BUDGET, "change": None},
    }
    return TimeBudget.from_parameters(params)


def _standard_train_budget() -> TrainTimeBudget:
    return TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))


@contextmanager
def _pipe_backed_process() -> Iterator[tuple[SimpleNamespace, int, int]]:
    in_r, in_w = os.pipe()
    out_r, out_w = os.pipe()
    err_r, err_w = os.pipe()
    handles = (
        os.fdopen(in_w, "wb", buffering=0),
        os.fdopen(out_r, "rb", buffering=0),
        os.fdopen(err_r, "rb", buffering=0),
    )
    proc = SimpleNamespace(
        pid=42424,
        stdin=handles[0],
        stdout=handles[1],
        stderr=handles[2],
        returncode=0,
    )
    try:
        yield proc, in_r, out_w
    finally:
        for handle in handles:
            handle.close()
        for fd in (in_r, out_w, err_w):
            os.close(fd)


@contextmanager
def _fake_clock_pipe(
    monkeypatch: pytest.MonkeyPatch,
    now_s: list[float],
    *,
    deadline: float,
    point_deadline: float | None = None,
    on_poll: list[object] | None = None,
) -> Iterator[tuple[SessionPipe, int]]:
    monkeypatch.setattr(
        "kamerton_benchmark.supervision.session_io.time.monotonic", lambda: now_s[0]
    )
    with _pipe_backed_process() as (proc, _in_r, out_w):

        def _poll() -> None:
            if on_poll and callable(on_poll[0]):
                on_poll[0](out_w)

        pipe = SessionPipe(
            cast(subprocess.Popen[bytes], proc),
            cancelled=lambda: False,
            poll=_poll,
            deadline=deadline,
            point_deadline=point_deadline,
        )
        try:
            yield pipe, out_w
        finally:
            pipe.close()


_PIPE_BOUNDARY_CASES = [
    pytest.param(
        _PipeBoundaryCase(600.0, 0.0, False, None, "BENCH_SESSION_TIMEOUT"),
        id="load-open-ready-600s",
    ),
    pytest.param(
        _PipeBoundaryCase(1800.0, 0.0, False, None, "BENCH_SESSION_TIMEOUT"),
        id="forward-command-1800s",
    ),
    pytest.param(
        _PipeBoundaryCase(300.0, 0.0, False, None, "BENCH_SESSION_TIMEOUT"),
        id="train-multistep-300s",
    ),
    pytest.param(
        _PipeBoundaryCase(3600.0, 0.0, True, None, "BENCH_SESSION_TIMEOUT"),
        id="train-single-step-3600s",
    ),
    pytest.param(
        _PipeBoundaryCase(3600.0, 0.0, True, None, "BENCH_SESSION_TIMEOUT"),
        id="finish-answer-wait-3600s",
    ),
    pytest.param(
        _PipeBoundaryCase(3600.0, 4000.0, True, 5400.0, "BENCH_POINT_WALL_LIMIT"),
        id="outer-point-5400s",
    ),
]


@pytest.mark.parametrize(
    "case",
    _PIPE_BOUNDARY_CASES,
    ids=[
        "load-open-ready-600s",
        "forward-command-1800s",
        "train-multistep-300s",
        "train-single-step-3600s",
        "finish-answer-wait-3600s",
        "outer-point-5400s",
    ],
)
def test_should_enforce_exact_limit_boundaries_when_session_pipe_exchanges(
    monkeypatch: pytest.MonkeyPatch,
    case: _PipeBoundaryCase,
) -> None:
    # Given: a SessionPipe on a deterministic fake monotonic clock starting at 100.0 s.
    base_s = 100.0
    effective_deadline = base_s + (
        case.point_limit_s if case.point_limit_s is not None else case.limit_s
    )
    point_deadline = None if case.point_limit_s is None else base_s + case.point_limit_s
    ack_frame = encode_frame(b'{"kind":"ack"}')
    req_frame = encode_frame(b'{"kind":"run"}')
    # When: exchanging 1 ns before the limit and again right at the exact limit.
    now_s = [base_s + case.start_offset_s]
    polls = [0]

    def _before_limit(out_w: int) -> None:
        polls[0] += 1
        if polls[0] == _POST_WRITE_POLL:
            now_s[0] = effective_deadline - _ONE_NS_S
            os.write(out_w, ack_frame)

    with _fake_clock_pipe(
        monkeypatch,
        now_s,
        deadline=base_s + case.start_offset_s + case.limit_s,
        point_deadline=point_deadline,
        on_poll=[_before_limit],
    ) as (pipe, _out_w):
        ex = pipe.exchange(
            req_frame, case.limit_s, ignore_session_deadline=case.ignore_session_deadline
        )
    # Pre-limit exchange succeeds cleanly without firing early.
    assert ex.body == b'{"kind":"ack"}'
    # Next jump the clock right to the exact limit before ack is accepted.
    now_s[0] = base_s + case.start_offset_s
    polls[0] = 0

    def _at_limit(out_w: int) -> None:
        polls[0] += 1
        if polls[0] == _POST_WRITE_POLL:
            now_s[0] = effective_deadline
            os.write(out_w, ack_frame)

    with (
        _fake_clock_pipe(
            monkeypatch,
            now_s,
            deadline=base_s + case.start_offset_s + case.limit_s,
            point_deadline=point_deadline,
            on_poll=[_at_limit],
        ) as (pipe, _out_w),
        pytest.raises(BenchmarkError) as caught,
    ):
        pipe.exchange(req_frame, case.limit_s, ignore_session_deadline=case.ignore_session_deadline)
    # Then: pre-limit exchange succeeds and the exact-limit exchange raises the error code.
    assert caught.value.code == case.expected_code


@pytest.mark.parametrize(
    "case",
    _PIPE_BOUNDARY_CASES,
    ids=[
        "load-open-ready-600s",
        "forward-command-1800s",
        "train-multistep-300s",
        "train-single-step-3600s",
        "finish-answer-wait-3600s",
        "outer-point-5400s",
    ],
)
def test_should_fire_limit_when_clock_jumps_between_guard_and_ack_read(
    monkeypatch: pytest.MonkeyPatch,
    case: _PipeBoundaryCase,
) -> None:
    # Given: a SessionPipe whose monotonic clock jumps across the exact limit AFTER _guard and
    # BEFORE the post-ack check for every command and outer limit.
    base_s = 100.0
    start_s = base_s + case.start_offset_s
    effective_deadline = base_s + (
        case.point_limit_s if case.point_limit_s is not None else case.limit_s
    )
    point_deadline = None if case.point_limit_s is None else base_s + case.point_limit_s
    ack_frame = encode_frame(b'{"kind":"ack"}')
    req_frame = encode_frame(b'{"kind":"run"}')
    reads = [0]
    polls = [0]

    def _jumping_clock() -> float:
        reads[0] += 1
        if reads[0] == 1:
            return start_s
        return (
            effective_deadline
            if reads[0] >= _POST_ACK_CLOCK_READ
            else effective_deadline - _ONE_NS_S
        )

    def _deliver_ack(out_w: int) -> None:
        polls[0] += 1
        if polls[0] == _POST_WRITE_POLL:
            os.write(out_w, ack_frame)

    with _fake_clock_pipe(
        monkeypatch,
        [start_s],
        deadline=start_s + case.limit_s,
        point_deadline=point_deadline,
        on_poll=[_deliver_ack],
    ) as (pipe, _out_w):
        monkeypatch.setattr(
            "kamerton_benchmark.supervision.session_io.time.monotonic", _jumping_clock
        )
        # When: exchanging while the clock jumps across the limit before the post-ack check.
        with pytest.raises(BenchmarkError) as caught:
            pipe.exchange(
                req_frame, case.limit_s, ignore_session_deadline=case.ignore_session_deadline
            )
    # Then: the post-ack deadline guard rejects the jump with the expected error code.
    assert caught.value.code == case.expected_code


def test_should_enforce_warmup_cap_and_windows_when_evaluating_boundaries() -> None:
    # Given: standard forward (600 s cap) and training (600 s cap, 4096 max rounds) budgets.
    fwd = _standard_forward_budget()
    trn = _standard_train_budget()
    unsettled = [100_000_000, 250_000_000, 100_000_000]
    settled = [500_000_000, 500_000_000, 500_000_000]
    # When: evaluating warm-up stop decisions across min, max, time-cap, and round boundaries.
    # Then: each boundary stays open 1 ns or 1 round before and fires exactly at the limit.
    assert evaluate_warm_stop(settled, _WARMUP_MIN_NS - 1, fwd) is None
    assert evaluate_warm_stop(settled, _WARMUP_MIN_NS, fwd) == "stable"
    # And: 30 s maximum does not trigger before 6 rounds or at 30 s - 1 ns, triggers at 30 s with 6.
    five_rounds = [*unsettled, 250_000_000, 100_000_000]
    six_rounds = [*five_rounds, 250_000_000]
    assert evaluate_warm_stop(five_rounds, _WARMUP_MAX_NS + _NS, fwd) is None
    assert evaluate_warm_stop(six_rounds, _WARMUP_MAX_NS - 1, fwd) is None
    assert evaluate_warm_stop(six_rounds, _WARMUP_MAX_NS, fwd) == "not_stable_at_maximum"
    # And: 600 s warm-up cap does not trigger at 600 s - 1 ns and triggers at 600 s (fwd & train).
    assert evaluate_warm_stop(unsettled, _WARMUP_CAP_NS - 1, fwd) is None
    assert evaluate_warm_stop(unsettled, _WARMUP_CAP_NS, fwd) == "warm_time_cap"
    assert evaluate_warm_stop(unsettled, _WARMUP_CAP_NS - 1, trn) is None
    assert evaluate_warm_stop(unsettled, _WARMUP_CAP_NS, trn) == "warm_time_cap"
    # And: training scored-start warm-up cap stops at 600 s but continues at 600 s - 1 ns.
    scored_plan = TrainSessionPlan("score", trn, 1, 6, 1, measured_intervals=3)
    assert scored_plan.next_run([TrainExchange("warm", 1, _WARMUP_CAP_NS - 1)]) == ("warm", 1)
    assert scored_plan.next_run([TrainExchange("warm", 1, _WARMUP_CAP_NS)]) == ("measured", 1)
    # And: 4096 max warm-up rounds does not fire at 4095 and fires at 4096.
    below_max = [100_000 if idx % 2 == 0 else 250_000 for idx in range(MAXIMUM_WARM_ROUNDS - 1)]
    at_max = [*below_max, 100_000]
    assert evaluate_warm_stop(below_max, _WARMUP_MIN_NS, trn) is None
    assert evaluate_warm_stop(at_max, _WARMUP_MIN_NS, trn) == "not_stable_at_maximum"


def test_should_enforce_scored_time_limits_when_evaluating_forward_and_training() -> None:
    # Given: standard forward (600 s scored limit) and training (900 s scored limit) Start-2 plans
    # after 6 prior intervals (cumulative 550 s fwd / 850 s train).
    fwd = _standard_forward_budget()
    trn = _standard_train_budget()
    fwd_plan = SessionPlan("score", fwd, 1, 1, measured_intervals=3)
    trn_plan = TrainSessionPlan("score", trn, 1, 1, 1, measured_intervals=3)
    fwd_warm = [Exchange("warm", 1, _WARMUP_MIN_NS)] * 3
    trn_warm = [TrainExchange("warm", 1, _WARMUP_MIN_NS)]
    fwd_prior = 550 * _NS
    trn_prior = 850 * _NS
    # When: 8 intervals total sit 1 ns below 600 s / 900 s, then the 9th crosses the limit.
    fwd_eight_just_under = [
        *fwd_warm,
        Exchange("measured", 1, 25 * _NS),
        Exchange("measured", 1, 25 * _NS - 1),
    ]
    fwd_eight_at_limit = [
        *fwd_warm,
        Exchange("measured", 1, 25 * _NS),
        Exchange("measured", 1, 25 * _NS),
    ]
    fwd_nine_crossing = [*fwd_eight_just_under, Exchange("measured", 1, 15 * _NS)]
    # Then: forward launches interval 9 at 600 s - 1 ns, stops before 9 at 600 s, complete after 9.
    assert policy_step(fwd_plan, fwd_eight_just_under, SessionLimits(100, fwd_prior)) == (
        "measured",
        1,
    )
    assert (
        policy_step(fwd_plan, fwd_eight_at_limit, SessionLimits(100, fwd_prior))
        == "scored_run_budget_seconds"
    )
    assert (
        policy_step(fwd_plan, fwd_nine_crossing, SessionLimits(100, fwd_prior)) == "policy_complete"
    )
    # And: training launches interval 9 at 900 s - 1 ns, stops before 9 at 900 s, complete after 9.
    trn_eight_just_under = [
        *trn_warm,
        TrainExchange("measured", 1, 25 * _NS),
        TrainExchange("measured", 1, 25 * _NS - 1),
    ]
    trn_eight_at_limit = [
        *trn_warm,
        TrainExchange("measured", 1, 25 * _NS),
        TrainExchange("measured", 1, 25 * _NS),
    ]
    trn_nine_crossing = [*trn_eight_just_under, TrainExchange("measured", 1, 15 * _NS)]
    assert train_policy_step(
        trn_plan, trn_eight_just_under, TrainSessionLimits(100, trn_prior)
    ) == ("measured", 1)
    assert (
        train_policy_step(trn_plan, trn_eight_at_limit, TrainSessionLimits(100, trn_prior))
        == "scored_run_budget_seconds"
    )
    assert (
        train_policy_step(trn_plan, trn_nine_crossing, TrainSessionLimits(100, trn_prior))
        == "policy_complete"
    )


def test_should_enforce_point_limit_and_dispatch_caps_when_running_training(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a deterministic fake clock at 5400 s boundary and fake session client.
    start_ns = 10_000 * _NS
    deadline_ns = start_ns + _OUTER_POINT_LIMIT_NS
    now_ns = [deadline_ns - 1]
    monkeypatch.setattr(time, "perf_counter_ns", lambda: now_ns[0])
    # When: checking remaining_point_ms at 5400 s and dispatching multi-step, single-step, finish.
    assert remaining_point_ms(deadline_ns) == 1
    now_ns[0] = deadline_ns
    with pytest.raises(BenchmarkError) as at_limit:
        remaining_point_ms(deadline_ns)
    assert at_limit.value.code == "BENCH_POINT_WALL_LIMIT"
    # And: training dispatch caps multi-step RUN at 300 s, single-step at 3600 s, FINISH at 3600 s.
    now_ns[0] = start_ns
    calls: list[tuple[str, int | None, int]] = []

    class _Recorder:
        def run_with_timeout_ms(self, work: int, ms: int, **_kw: object) -> JsonObject:
            calls.append(("run_ms", work, ms))
            return {"duration_ns": _ONE_MS_NS}

        def run(
            self, work: int, *, timeout_seconds: int | None = None, **_kw: object
        ) -> JsonObject:
            calls.append(("run_s", work, timeout_seconds or 0))
            return {"duration_ns": _ONE_MS_NS}

        def finish(self, *, timeout_milliseconds: int | None = None, **_kw: object) -> JsonObject:
            calls.append(("finish_ms", None, timeout_milliseconds or 0))
            return {"duration_ns": _ONE_MS_NS}

    plan = TrainSessionPlan("score", _standard_train_budget(), 4, 1, 4)
    ctx = cast(MeasurementContext, SimpleNamespace(deadline_ns=deadline_ns))
    rec = cast(OrdinarySessionClient, _Recorder())
    run_one_step(ctx, rec, plan, (Path("w"), {}, False), StepDispatchSpec("measured", 4))
    run_one_step(ctx, rec, plan, (Path("w"), {}, False), StepDispatchSpec("measured", 1))
    finish_or_stop_session(
        rec,
        plan,
        FinishSessionSpec(
            history=[TrainExchange("measured", 1, _ONE_MS_NS)],
            stop="policy_complete",
            deadline_ns=deadline_ns,
        ),
    )
    # Then: point limit enforces 5400 s and training dispatch caps match 300 s, 3600 s, 3600 s.
    assert calls == [
        ("run_ms", 4, 300_000),
        ("run_s", 1, 3600),
        ("finish_ms", None, 3_600_000),
    ]


def test_should_accept_v4_and_refuse_legacy_budget_when_loading_meas_decision() -> None:
    # Given: the live v4 MEAS-001 decision document and a legacy v1 budget policy.
    repo_root = Path(__file__).resolve().parents[5]
    current_doc = load_json(repo_root / "spec/decisions/MEAS-001.json", "MEAS-001")
    current_policy = cast(JsonObject, current_doc["normative_value"])
    no_change = cast(JsonObject, None)
    # When: deriving forward and training session parameters from both policies.
    fwd_params = forward_session_parameters(
        current_policy, inference_cycle_length=1, change=no_change
    )
    trn_params = train_session_parameters(current_policy, train_cycle_length=2, change=None)
    assert (
        cast(JsonObject, fwd_params["session_time_budget"])["scored_run_budget_seconds"]
        == _FORWARD_SCORED_LIMIT_S
    )
    assert (
        cast(JsonObject, trn_params["session_time_budget"])["scored_run_budget_seconds"]
        == _TRAIN_SCORED_LIMIT_S
    )
    assert (
        cast(JsonObject, trn_params["session_time_budget"])["step_safety_limit_seconds"]
        == _SINGLE_STEP_LIMIT_S
    )
    assert cast(JsonObject, fwd_params["session_time_budget"])["point_wall_time_limit_seconds"] == (
        _OUTER_POINT_LIMIT_S
    )
    legacy_sampling: JsonObject = {
        "interval_count": 9,
        "stable_last": 3,
        "stable_ratio_max": "1.10",
    }
    legacy_fwd_budget: JsonObject = {
        key: value
        for key, value in STANDARD_FORWARD_TIME_BUDGET.items()
        if key not in {"scored_run_budget_seconds", "point_wall_time_limit_seconds"}
    }
    legacy_fwd_budget["wall_time_limit_seconds"] = 300
    legacy_trn_budget: JsonObject = {
        key: value
        for key, value in STANDARD_TRAIN_TIME_BUDGET.items()
        if key not in {"scored_run_budget_seconds", "point_wall_time_limit_seconds"}
    }
    legacy_trn_budget["wall_time_limit_seconds"] = 900
    legacy_policy = synthetic_meas_normative(
        forward_sampling=legacy_sampling,
        forward_budget=legacy_fwd_budget,
        train_sampling=dict(legacy_sampling),
        train_budget=legacy_trn_budget,
    )
    with pytest.raises(BenchmarkError) as refused_fwd:
        forward_session_parameters(legacy_policy, inference_cycle_length=1, change=no_change)
    # Then: live v4 budgets match normative limits and legacy v1 budgets fail closed.
    assert refused_fwd.value.code == "BENCH_MEAS_SELECTION"
    with pytest.raises(BenchmarkError) as refused_trn:
        train_session_parameters(legacy_policy, train_cycle_length=2, change=None)
    assert refused_trn.value.code == "BENCH_MEAS_SELECTION"
