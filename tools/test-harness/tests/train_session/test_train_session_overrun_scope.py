"""Tests for train_session RUN/FINISH overrun scope and step safety limit scoping."""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.supervision.session_io import SessionPipe
from kamerton_benchmark.supervision.worker import WorkerClient, _session_exchange
from kamerton_benchmark.supervision.worker_session import ActiveSession
from kamerton_benchmark.time_budget.time_budget_shared import SessionEvidenceRoom
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import TrainSessionPlan
from kamerton_benchmark.train_session.session import _execute_session_loop, _SessionRunConfig

from train_session.test_train_session_policy import valid_train_parameters

_SESSION_WINDOW_NS = 300_000_000_000


class _FakeLoopSession:
    def __init__(
        self,
        plan: TrainSessionPlan,
        calls: list[tuple[str, int | None, int | None, bool, bool]],
        now_ns: list[int],
        *,
        step_duration_ns: int | None,
        enforce_session_window: bool,
    ) -> None:
        self._plan = plan
        self._calls = calls
        self._ready_ns = now_ns[0]
        self._now_ns = now_ns
        self._step_duration_ns = step_duration_ns
        self._enforce_session_window = enforce_session_window
        self.ready: JsonObject = {
            "wall_observation": {"completed_ns": self._ready_ns},
            "load_wall_observation": {"duration_ns": 5_000_000},
        }

    def empty(self) -> JsonObject:
        self._now_ns[0] += 1_000_000
        return {"wall_observation": {"completed_ns": self._now_ns[0]}}

    def _execute_run(
        self,
        work_count: int,
        timeout_ms: int | None,
        allow_session_overrun: bool,
    ) -> JsonObject:
        self._calls.append(("run", work_count, timeout_ms, allow_session_overrun, False))
        duration = (
            self._step_duration_ns * work_count
            if self._step_duration_ns is not None
            else (10_000_000_000 if work_count == 1 else 5_000_000_000)
        )
        self._now_ns[0] += duration
        if (
            self._enforce_session_window
            and not allow_session_overrun
            and self._now_ns[0] - self._ready_ns >= _SESSION_WINDOW_NS
        ):
            raise BenchmarkError("BENCH_SESSION_TIMEOUT", "ordinary session deadline expired")
        return {"duration_ns": duration, "wall_observation": {"completed_ns": self._now_ns[0]}}

    def run(
        self,
        work_count: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        timeout_seconds: int | None = None,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        del observe_steady_memory, observe_gpu_memory
        timeout_ms = None if timeout_seconds is None else timeout_seconds * 1_000
        return self._execute_run(work_count, timeout_ms, allow_session_overrun)

    def run_with_timeout_ms(
        self,
        work_count: int,
        timeout_milliseconds: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        del observe_steady_memory, observe_gpu_memory
        return self._execute_run(work_count, timeout_milliseconds, allow_session_overrun)

    def finish(
        self,
        *,
        timeout_seconds: int | None = None,
        timeout_milliseconds: int | None = None,
        allow_session_overrun: bool = False,
        slow_point_cleanup: bool = False,
    ) -> JsonObject:
        timeout_ms = (
            timeout_milliseconds
            if timeout_milliseconds is not None
            else (None if timeout_seconds is None else timeout_seconds * 1_000)
        )
        self._calls.append(("finish", None, timeout_ms, allow_session_overrun, slow_point_cleanup))
        return {"duration_ns": 1_000_000}


def _run_fake_loop(
    plan: TrainSessionPlan,
    *,
    step_duration_ns: int | None = None,
    enforce_session_window: bool = False,
) -> tuple[list[tuple[str, int | None, int | None, bool, bool]], list[JsonValue], str]:
    calls: list[tuple[str, int | None, int | None, bool, bool]] = []
    ready_ns = 1_000_000_000
    load_ns = 5_000_000
    now_ns = [ready_ns]

    @contextmanager
    def _open(_declaration: SessionDeclaration) -> Iterator[_FakeLoopSession]:
        yield _FakeLoopSession(
            plan,
            calls,
            now_ns,
            step_duration_ns=step_duration_ns,
            enforce_session_window=enforce_session_window,
        )

    room = cast(
        SessionEvidenceRoom, SimpleNamespace(observe=lambda: None, allows=lambda _count: True)
    )
    context = cast(
        MeasurementContext,
        SimpleNamespace(
            worker=cast(WorkerClient, SimpleNamespace(ordinary_session=_open)),
            deadline_ns=None,
        ),
    )
    decl = SessionDeclaration("work", "train", 30, 100, {}, {}, positive_prefix=True)
    invocation: JsonObject = {
        "session_work_limit": 100,
        "point_started_ns": ready_ns - load_ns,
        "prior_scored_run_ns": 0,
    }
    trace, stop = _execute_session_loop(
        context, decl, plan, room, _SessionRunConfig(invocation, False, Path("work"))
    )
    return calls, trace, stop


def test_should_bound_non_scored_runs_and_finish_when_overrun_scope_is_enforced() -> None:
    # Given: calibration, finish_reference, correctness, W=1/fast score, and slow W=1 score
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))
    expected_finish_ms = 3_600_000
    expected_step_limit_ms = 3_600_000
    expected_multi_step_ms = 300_000
    plans = (
        TrainSessionPlan("calibration", budget),
        TrainSessionPlan("finish_reference", budget, measured_work=1),
        TrainSessionPlan("correctness", budget),
        TrainSessionPlan("score", budget, 1, 1, 4),
        TrainSessionPlan("score", budget, 2, 1, 4),
        TrainSessionPlan("score", budget, 1, 1, 1),
    )

    # When: executing every stage through _execute_session_loop
    observed = [(plan.stage, _run_fake_loop(plan)[0]) for plan in plans]

    # Then: every RUN(1) pins step_safety_limit_seconds (3600 s) with allow_session_overrun=True,
    # RUN(N>1) pins the 300 s multi-step hang limit with allow_session_overrun=False, and every
    # FINISH pins answer_wait_limit_seconds (3600 s).
    for stage, calls in observed:
        run_calls = [item for item in calls if item[0] == "run"]
        finish_calls = [item for item in calls if item[0] == "finish"]
        assert finish_calls == [("finish", None, expected_finish_ms, True, False)]
        if stage == "correctness":
            assert run_calls == [("run", 1, expected_step_limit_ms, True, False)]
        else:
            assert all(item[3] is (item[1] == 1) for item in run_calls)
            assert all(
                item[2] == (expected_step_limit_ms if item[1] == 1 else expected_multi_step_ms)
                for item in run_calls
            )

    # And: a hung child under finite timeout + ignore_session_deadline still raises timeout promptly
    with subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as proc:
        pipe = SessionPipe(
            proc,
            cancelled=lambda: False,
            poll=lambda: None,
            deadline=time.monotonic() - 10.0,
        )
        try:
            with pytest.raises(BenchmarkError) as err_timeout:
                pipe.exchange(b"\x00\x00\x00\x02{}", 0.1, ignore_session_deadline=True)
            assert err_timeout.value.code == "BENCH_SESSION_TIMEOUT"
        finally:
            pipe.close()
            proc.kill()
            proc.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)


def test_should_refuse_invalid_finish_cleanup_controls_when_overrun_is_disabled() -> None:
    # Given: a minimal active session and an ordinary session client.
    fake_active = object.__new__(ActiveSession)
    fake_active._closed = False
    fake_active.state = cast(
        SessionState,
        SimpleNamespace(work_limit=10, command=lambda _kind, _count: b"\x00\x00\x00\x02{}"),
    )
    dummy_client = OrdinarySessionClient(
        lambda _req: {"kind": "session_ack"},
        SessionDeclaration("work", "train", 30, 10, {}, {}),
        {},
        Path(),
    )
    # When: unbounded timeouts, non-bool slow_point_cleanup, or slow_point_cleanup without overrun
    # reach ActiveSession, the worker dispatch, or the session client.
    for command, work in (("run", 1), ("finish", None)):
        payload: JsonObject = {
            "command": command,
            "timeout_milliseconds": None,
            "allow_session_overrun": True,
        }
        if work is not None:
            payload["work_count"] = work
        with pytest.raises(BenchmarkError, match="finite timeout_milliseconds") as err_unbounded:
            fake_active.exchange(payload)
        assert err_unbounded.value.code == "BENCH_SESSION_ORDER"
    with pytest.raises(BenchmarkError, match="slow_point_cleanup requires") as err_worker_flag:
        _session_exchange(
            fake_active,
            {
                "kind": "session",
                "command": "finish",
                "timeout_milliseconds": 1000,
                "slow_point_cleanup": True,
            },
        )
    with pytest.raises(BenchmarkError, match="must be boolean") as err_worker_type:
        _session_exchange(
            fake_active,
            {
                "kind": "session",
                "command": "finish",
                "timeout_milliseconds": 1000,
                "allow_session_overrun": True,
                "slow_point_cleanup": 1,
            },
        )
    with pytest.raises(BenchmarkError, match="slow_point_cleanup requires") as err_client_flag:
        dummy_client.finish(allow_session_overrun=False, slow_point_cleanup=True)
    # Then: every malformed control combination fails closed with BENCH_SESSION_ORDER.
    assert err_worker_flag.value.code == "BENCH_SESSION_ORDER"
    assert err_worker_type.value.code == "BENCH_SESSION_ORDER"
    assert err_client_flag.value.code == "BENCH_SESSION_ORDER"


@pytest.mark.parametrize(
    ("step_seconds", "expected_cal_runs"),
    (
        pytest.param(350, 2, id="two-rounds-cross-warm-cap"),
        pytest.param(200, 3, id="three-rounds-settle-stable"),
    ),
)
def test_should_allow_slow_single_step_past_session_window_when_ramping_calibrating_and_scoring(
    step_seconds: int,
    expected_cal_runs: int,
) -> None:
    # Given: a slow W=1, N=1 engine whose RUN(1) takes 200s or 350s per step
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=2))
    step_ns = step_seconds * 1_000_000_000
    expected_step_limit_ms = 3_600_000
    expected_finish_ms = 3_600_000

    # When: running calibration and scored W=1, N=1 sessions with session-deadline enforcement
    cal_calls, _cal_trace, cal_stop = _run_fake_loop(
        TrainSessionPlan("calibration", budget),
        step_duration_ns=step_ns,
        enforce_session_window=True,
    )
    score_calls, _score_trace, score_stop = _run_fake_loop(
        TrainSessionPlan("score", budget, 1, 1, 1),
        step_duration_ns=step_ns,
        enforce_session_window=True,
    )

    # Then: every RUN(1) uses step_safety_limit_seconds and FINISH uses answer_wait_limit_seconds
    cal_runs = [item for item in cal_calls if item[0] == "run"]
    score_runs = [item for item in score_calls if item[0] == "run"]
    assert cal_stop == "policy_complete"
    assert cal_runs == [("run", 1, expected_step_limit_ms, True, False)] * expected_cal_runs
    assert score_stop == "policy_complete"
    assert score_runs == [("run", 1, expected_step_limit_ms, True, False)] * 2
    assert cal_calls[-1] == ("finish", None, expected_finish_ms, True, False)
    assert score_calls[-1] == ("finish", None, expected_finish_ms, True, False)

    # And: a multi-step RUN(count > 1) that crosses the session deadline still aborts on timeout
    with pytest.raises(BenchmarkError, match="ordinary session deadline expired") as err_multi:
        _run_fake_loop(
            TrainSessionPlan("score", budget, 2, 1, 4),
            step_duration_ns=200_000_000_000,
            enforce_session_window=True,
        )
    assert err_multi.value.code == "BENCH_SESSION_TIMEOUT"
