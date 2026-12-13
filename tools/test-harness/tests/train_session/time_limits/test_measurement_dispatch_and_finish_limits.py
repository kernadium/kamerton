"""Dispatch, controller open-wait, shared FINISH deadline, and MEAS selection boundary tests."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace as dataclass_replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.forward_session.time_budget import SessionPlan
from kamerton_benchmark.forward_session.time_budget_session import (
    SessionLimits,
    _execute_forward_session,
    _forward_declaration,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    sha256_bytes,
)
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA
from kamerton_benchmark.ordinary.ordinary_session import encode_frame
from kamerton_benchmark.storage.completion_bytes import CompletionReadPlan
from kamerton_benchmark.supervision import worker as worker_mod
from kamerton_benchmark.supervision import worker_monitor as worker_monitor_mod
from kamerton_benchmark.supervision import worker_session as worker_session_mod
from kamerton_benchmark.supervision.process_supervision import CLEAN_DESCENDANTS_STATUS
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.time_budget.time_budget_shared import SessionEvidenceRoom
from kamerton_benchmark.train_session.policy import TrainSessionPlan
from kamerton_benchmark.train_session.session_limits import StepDispatchSpec, run_one_step
from meas_policy_test_support import STANDARD_FORWARD_TIME_BUDGET

from train_session.time_limits.test_measurement_limit_boundaries import (
    _CONTROLLER_READ_ADVANCE,
    _EXPECTED_FORWARD_TRACE_LEN,
    _NS,
    _POST_WRITE_POLL,
    _WARM_ROUNDS_FOR_STABLE,
    _pipe_backed_process,
    _RealSessionConfig,
    _standard_forward_budget,
    _standard_train_budget,
)
from train_session.time_limits.test_measurement_warmup_and_loading_limits import (
    _open_real_active_session,
    _patch_real_worker_clock,
    _ready_frame,
    _real_open_request,
)


def _build_forward_dispatch_exchange(
    active: worker_session_mod.ActiveSession,
    out_w: int,
    now_ns: list[int],
    *,
    session_id: str,
    timing: tuple[int, int],
) -> Callable[[JsonObject], JsonObject]:
    dispatch_at_ns, reply_at_ns = timing
    total_work = [0]
    run_index = [0]

    def _frame(payload: JsonObject) -> bytes:
        return encode_frame(canonical_json_bytes(payload))

    def _completed_ack(advance_to_reply: bool) -> bytes:
        total_work[0] += 4
        if advance_to_reply:
            now_ns[0] = reply_at_ns
        else:
            now_ns[0] += 700_000_000
        return _frame(
            {
                "kind": "completed",
                "sequence": active.state.sequence,
                "session_id": session_id,
                "completed_work": 4,
                "completed_total_work": total_work[0],
            }
        )

    step_script: list[Callable[[], bytes]] = [
        lambda: _ready_frame(active, session_id),
        lambda: _frame({"kind": "empty", "sequence": 1, "session_id": session_id}),
        *(lambda: _completed_ack(False) for _ in range(_WARM_ROUNDS_FOR_STABLE)),
        lambda: _completed_ack(True),
    ]
    warm_done_index = 2 + _WARM_ROUNDS_FOR_STABLE

    def _run_exchange(req: JsonObject) -> JsonObject:
        command = str(req["command"])
        if command == "finish":
            return {
                "kind": "session_ack",
                "duration_ns": 1_000,
                "ordinary_completion": {"status": "succeeded"},
            }
        polls = [0]
        orig_poll = active.pipe.poll

        def _script_poll() -> None:
            orig_poll()
            polls[0] += 1
            if polls[0] == _POST_WRITE_POLL:
                frame = step_script[run_index[0]]()
                run_index[0] += 1
                os.write(out_w, frame)

        active.pipe.poll = _script_poll
        try:
            ack = (
                active.start(int(str(req["timeout_milliseconds"])) / 1000)
                if command == "open"
                else active.exchange(req)
            )
        finally:
            active.pipe.poll = orig_poll
        if run_index[0] == warm_done_index:
            now_ns[0] = dispatch_at_ns
        return ack

    return _run_exchange


@pytest.mark.parametrize(
    ("dispatch_at_ns", "reply_at_ns", "expected_error"),
    [
        pytest.param(
            710 * _NS, 1910 * _NS, None, id="multi-fwd-1200s-after-710s-past-ready-plus-1800"
        ),
        pytest.param(
            710 * _NS, 2510 * _NS - 1, None, id="multi-fwd-1ns-before-1800s-from-dispatch"
        ),
        pytest.param(
            710 * _NS,
            2510 * _NS,
            "BENCH_SESSION_TIMEOUT",
            id="multi-fwd-at-1800s-from-dispatch",
        ),
        pytest.param(
            4000 * _NS, 5500 * _NS - 1, None, id="multi-fwd-1ns-before-5500s-outer-point-limit"
        ),
        pytest.param(
            4000 * _NS,
            5500 * _NS,
            "BENCH_POINT_WALL_LIMIT",
            id="multi-fwd-at-5500s-outer-point-limit",
        ),
    ],
)
def test_should_enforce_forward_hang_and_outer_limits_when_dispatching_real_session(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    dispatch_at_ns: int,
    reply_at_ns: int,
    expected_error: str | None,
) -> None:
    # Given: a real forward session with a 1800 s command limit and 5400 s outer point limit.
    now_ns = [100 * _NS]
    _patch_real_worker_clock(monkeypatch, now_ns)
    session_id = "1" * 32
    point_deadline_s = 5500.0
    point_deadline_ns = int(point_deadline_s * _NS)
    plan = SessionPlan("score", _standard_forward_budget(), 4, 4, measured_intervals=1)
    base_ctx = cast(
        MeasurementContext,
        SimpleNamespace(
            cell=SimpleNamespace(timeout_seconds=1800),
            plan=SimpleNamespace(
                measurement_parameters={
                    "measurement_basis": "ordinary_forward_session",
                    "session_time_budget": {**STANDARD_FORWARD_TIME_BUDGET, "change": None},
                }
            ),
            deadline_ns=point_deadline_ns,
        ),
    )
    declaration = _forward_declaration(base_ctx, Path("sample"), plan, 64, ({}, {}))
    with _pipe_backed_process() as (proc, _in_r, out_w):
        active, bundle_fd = _open_real_active_session(
            tmp_path,
            monkeypatch,
            now_ns,
            proc,
            _RealSessionConfig(session_id, 0.0, 0.0, point_deadline_s),
        )
        try:
            run_exchange = _build_forward_dispatch_exchange(
                active, out_w, now_ns, session_id=session_id, timing=(dispatch_at_ns, reply_at_ns)
            )

            @contextmanager
            def _open_session(decl: SessionDeclaration) -> Iterator[OrdinarySessionClient]:
                yield OrdinarySessionClient(run_exchange, decl, {}, tmp_path)

            ctx = cast(
                MeasurementContext,
                SimpleNamespace(
                    cell=SimpleNamespace(timeout_seconds=1800),
                    deadline_ns=point_deadline_ns,
                    worker=SimpleNamespace(ordinary_session=_open_session),
                ),
            )
            room = cast(
                SessionEvidenceRoom, SimpleNamespace(observe=lambda: None, allows=lambda _n: True)
            )
            # When: executing the forward session with the scripted dispatch and reply timestamps.
            # Then: replies before the limits complete with a 1900 s deadline and limit hits fail.
            if expected_error is None:
                trace, stop, _forced = _execute_forward_session(
                    ctx, declaration, plan, room, SessionLimits(64, 0)
                )
                assert stop == "policy_complete"
                assert len(trace) == _EXPECTED_FORWARD_TRACE_LEN
                expected_deadline_s = 1900.0
                assert active.pipe.deadline == expected_deadline_s
            else:
                with pytest.raises(BenchmarkError) as caught:
                    _execute_forward_session(ctx, declaration, plan, room, SessionLimits(64, 0))
                assert caught.value.code == expected_error
        finally:
            active.pipe.close()
            active.resources.cleanup.close()
            os.close(bundle_fd)


def test_should_bound_controller_open_wait_when_point_deadline_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: open requests with point deadlines and a deterministic fake worker clock.
    now_ns = [70 * _NS]
    _patch_real_worker_clock(monkeypatch, now_ns)
    open_req = _real_open_request(
        "2" * 32,
        load_timeout_ms=600_000,
        point_deadline_ns=5470 * _NS,
        post_ready_s=1800,
    )
    tight_req = _real_open_request(
        "3" * 32,
        load_timeout_ms=600_000,
        point_deadline_ns=500 * _NS,
        post_ready_s=1800,
    )
    # When: computing exchange read timeouts and running controller open exchanges.
    expected_open_timeout_s = 5415.0
    expected_tight_timeout_s = 445.0
    assert worker_mod._exchange_read_timeout(open_req) == expected_open_timeout_s
    assert worker_mod._exchange_read_timeout(tight_req) == expected_tight_timeout_s
    stops: list[str] = []
    monkeypatch.setattr(
        worker_monitor_mod, "stop_supervisor", lambda _proc: stops.append("stopped")
    )

    def _run_real_client_open(reply_at_ns: int | None, silent_jump_ns: int) -> JsonObject:
        with _pipe_backed_process() as (proc, _in_r, out_w):
            proc.poll = lambda: None
            client = object.__new__(worker_mod.WorkerClient)
            client._process = cast(subprocess.Popen[bytes], proc)
            client._input = proc.stdin
            client._bundle_root = tmp_path
            client._stopped_for_fault = False
            client._session_answer_wait_ms = 3_600_000
            reads = [0]

            def _stepping_mono() -> float:
                reads[0] += 1
                if reads[0] == _CONTROLLER_READ_ADVANCE:
                    if reply_at_ns is not None:
                        now_ns[0] = reply_at_ns
                        os.write(
                            out_w,
                            canonical_json_bytes(
                                {"schema": WORKER_RESPONSE_SCHEMA, "kind": "session_ack"}
                            )
                            + b"\n",
                        )
                    else:
                        now_ns[0] = silent_jump_ns
                return now_ns[0] / _NS

            monkeypatch.setattr(time, "monotonic", _stepping_mono)
            return client._exchange(open_req)

    now_ns[0] = 70 * _NS
    assert _run_real_client_open(1000 * _NS - 1, 5485 * _NS)["kind"] == "session_ack"
    assert stops == []
    now_ns[0] = 70 * _NS
    assert _run_real_client_open(5485 * _NS - 1, 5485 * _NS)["kind"] == "session_ack"
    assert stops == []
    now_ns[0] = 70 * _NS
    with pytest.raises(BenchmarkError) as err_silent:
        _run_real_client_open(None, 5485 * _NS)
    # Then: read timeouts track remaining point time and silent waits past deadline fail.
    assert err_silent.value.code == "BENCH_WORKER_TIMEOUT"
    assert stops == ["stopped"]


def _configure_finish_session(
    active: worker_session_mod.ActiveSession,
    monkeypatch: pytest.MonkeyPatch,
    session_id: str,
) -> bytes:
    report_bytes = b'{"status":"success"}'
    report_ref: JsonObject = {
        "name": "report",
        "contract_id": "kamerton:report:1.0",
        "media_type": "application/json",
        "path": "outputs/report.json",
        "byte_count": len(report_bytes),
        "sha256": sha256_bytes(report_bytes),
    }
    active.state.ready = True
    active.state.completed_work = 1
    active.state.attempted_work = 1
    active.state.sequence = 2
    active.resources = dataclass_replace(
        active.resources,
        plan=cast(
            CompletionReadPlan,
            SimpleNamespace(
                consume=lambda: SimpleNamespace(
                    files=[SimpleNamespace(path="outputs/report.json", payload=report_bytes)],
                    close=lambda: None,
                )
            ),
        ),
        completion=lambda *_a: {"status": "succeeded"},
    )
    monkeypatch.setattr(worker_session_mod, "verify_finished_report", lambda *_a: None)
    monkeypatch.setattr(
        worker_session_mod, "terminate_descendants", lambda *_a, **_kw: CLEAN_DESCENDANTS_STATUS
    )
    return encode_frame(
        canonical_json_bytes(
            {
                "kind": "finished",
                "sequence": 3,
                "session_id": session_id,
                "completed_total_work": 1,
                "report": report_ref,
            }
        )
    )


@pytest.mark.parametrize(
    ("exit_at_ns", "expected_error"),
    [
        pytest.param(3700 * _NS - 1, None, id="exit-1ns-before-shared-3600s-finish-deadline"),
        pytest.param(
            3700 * _NS, "BENCH_SESSION_TIMEOUT", id="hang-at-shared-3600s-finish-deadline"
        ),
    ],
)
def test_should_share_finish_deadline_when_waiting_for_terminal_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exit_at_ns: int,
    expected_error: str | None,
) -> None:
    # Given: an active session configured to finish with a shared 3600 s finish deadline.
    now_ns = [100 * _NS]
    _patch_real_worker_clock(monkeypatch, now_ns)
    session_id = "4" * 32
    with _pipe_backed_process() as (proc, _in_r, out_w):
        proc.returncode = None
        active, bundle_fd = _open_real_active_session(
            tmp_path,
            monkeypatch,
            now_ns,
            proc,
            _RealSessionConfig(session_id, 0.0, 0.0, 5500.0),
        )
        try:
            finish_frame = _configure_finish_session(active, monkeypatch, session_id)
            polls = [0]
            closed_out = [False]

            def _drive_finish() -> None:
                polls[0] += 1
                if polls[0] == _POST_WRITE_POLL:
                    now_ns[0] = 3690 * _NS
                    os.write(out_w, finish_frame)
                elif polls[0] > _POST_WRITE_POLL:
                    now_ns[0] = exit_at_ns
                    if not closed_out[0] and expected_error is None:
                        closed_out[0] = True
                        active.pipe._selector.unregister(active.pipe.output_fd)
                        active.pipe._selector.unregister(active.pipe.error_fd)
                        proc.returncode = 0

            active.pipe.poll = _drive_finish
            finish_req: JsonObject = {
                "command": "finish",
                "timeout_milliseconds": 3_600_000,
                "allow_session_overrun": True,
                "point_deadline_monotonic_ns": 5500 * _NS,
            }
            # When: exchanging the finish request while the process exits before or at the deadline.
            # Then: exits before 3600 s return session_ack and hangs at 3600 s raise timeout.
            if expected_error is None:
                assert active.exchange(finish_req)["kind"] == "session_ack"
            else:
                with pytest.raises(BenchmarkError) as caught:
                    active.exchange(finish_req)
                assert caught.value.code == expected_error
        finally:
            active.pipe.close()
            active.resources.cleanup.close()
            os.close(bundle_fd)


def _multistep_ack_exchange(
    active: worker_session_mod.ActiveSession,
    out_w: int,
    now_ns: list[int],
    session_id: str,
    reply_at_ns: int,
) -> Callable[[JsonObject], JsonObject]:
    def _exchange(req: JsonObject) -> JsonObject:
        if req["command"] == "open":
            return {"kind": "session_ack"}
        polls = [0]
        orig_poll = active.pipe.poll

        def _ack_poll() -> None:
            orig_poll()
            polls[0] += 1
            if polls[0] == _POST_WRITE_POLL:
                now_ns[0] = reply_at_ns
                frame = encode_frame(
                    canonical_json_bytes(
                        {
                            "kind": "completed",
                            "sequence": active.state.sequence,
                            "session_id": session_id,
                            "completed_work": 4,
                            "completed_total_work": 4,
                        }
                    )
                )
                os.write(out_w, frame)

        active.pipe.poll = _ack_poll
        try:
            return active.exchange(req)
        finally:
            active.pipe.poll = orig_poll

    return _exchange


@pytest.mark.parametrize(
    ("point_deadline_s", "reply_at_ns", "expected_error"),
    [
        pytest.param(5500.0, 400 * _NS - 1, None, id="multistep-1ns-before-300s"),
        pytest.param(5500.0, 400 * _NS, "BENCH_SESSION_TIMEOUT", id="multistep-at-300s"),
        pytest.param(220.0, 220 * _NS - 1, None, id="multistep-1ns-before-outer-point-limit"),
        pytest.param(
            220.0, 220 * _NS, "BENCH_POINT_WALL_LIMIT", id="multistep-at-outer-point-limit"
        ),
    ],
)
def test_should_enforce_multistep_clamp_and_outer_limit_when_dispatching_training(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    point_deadline_s: float,
    reply_at_ns: int,
    expected_error: str | None,
) -> None:
    # Given: a real training session dispatching a 4-step measured run against the deadlines.
    now_ns = [100 * _NS]
    _patch_real_worker_clock(monkeypatch, now_ns)
    session_id = "5" * 32
    plan = TrainSessionPlan("score", _standard_train_budget(), 4, 1, 4)
    decl = SessionDeclaration(
        "sample",
        "train",
        3600,
        64,
        {},
        {},
        positive_prefix=True,
        point_deadline_ns=int(point_deadline_s * _NS),
    )
    with _pipe_backed_process() as (proc, _in_r, out_w):
        active, bundle_fd = _open_real_active_session(
            tmp_path,
            monkeypatch,
            now_ns,
            proc,
            _RealSessionConfig(session_id, 0.0, 0.0, point_deadline_s, post_ready_s=3600),
        )
        try:
            active.state.ready = True
            active.pipe.deadline = 100.0 + 3600.0
            client = OrdinarySessionClient(
                _multistep_ack_exchange(active, out_w, now_ns, session_id, reply_at_ns),
                decl,
                {},
                tmp_path,
            )
            ctx = cast(MeasurementContext, SimpleNamespace(deadline_ns=int(point_deadline_s * _NS)))
            # When: executing the multi-step training dispatch under the scripted reply timestamp.
            # Then: replies before both limits return session_ack and limit hits raise the code.
            if expected_error is None:
                ack = run_one_step(
                    ctx, client, plan, (tmp_path, {}, False), StepDispatchSpec("measured", 4)
                )
                assert ack["kind"] == "session_ack"
            else:
                with pytest.raises(BenchmarkError) as caught:
                    run_one_step(
                        ctx, client, plan, (tmp_path, {}, False), StepDispatchSpec("measured", 4)
                    )
                assert caught.value.code == expected_error
        finally:
            active.pipe.close()
            active.resources.cleanup.close()
            os.close(bundle_fd)
