"""Real-pipe FINISH ACK/cleanup separation and SessionPipe deadline boundary tests."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.ordinary.ordinary_session import (
    SessionState,
    fresh_session_id,
)
from kamerton_benchmark.storage.completion_bytes import CompletionReadPlan, read_captured_file
from kamerton_benchmark.supervision.process_supervision import (
    UtilizationSampler,
    terminate_descendants,
)
from kamerton_benchmark.supervision.worker import _exchange_read_timeout
from kamerton_benchmark.supervision.worker_session import ActiveSession, SessionResources

_SHORT_FINISH_TIMEOUT_MS = 250
_POST_ACK_CLEANUP_SLEEP_S = 0.45
_HUNG_CLEANUP_SLEEP_S = 5.0
_HUNG_CLEANUP_LIMIT_MS = 350
_STRICT_SESSION_REMAINING_S = 0.30
_STRICT_CLEANUP_WALL_CAP_S = 2.5
_EXPECTED_CLAMPED_FINISH_WATCHDOG_S = 3615.01
_SEQUENTIAL_FINISH_PHASE_MS = 60_000
_EXPECTED_SEQUENTIAL_FINISH_WATCHDOG_S = 135.0
_EXPECTED_STRICT_FINISH_WATCHDOG_S = 15.01
_VALID_SEQUENTIAL_FINISH_TOTAL_S = 90.0

_CHILD_PROTOCOL_SCRIPT = textwrap.dedent(
    """
    import hashlib, json, struct, sys, time
    post_ack_sleep = float(sys.argv[1])
    report_bytes = sys.argv[2].encode("utf-8")
    source_binding = json.loads(sys.argv[3])
    report_ref = {
        "name": "report",
        "contract_id": "kamerton:report:1.0",
        "media_type": "application/json",
        "path": "outputs/report.json",
        "byte_count": str(len(report_bytes)),
        "sha256": hashlib.sha256(report_bytes).hexdigest(),
    }

    def read_frame():
        header = sys.stdin.buffer.read(4)
        if len(header) != 4:
            return None
        size = struct.unpack(">I", header)[0]
        return json.loads(sys.stdin.buffer.read(size))

    def send_frame(obj):
        body = json.dumps(obj, separators=(",", ":"), sort_keys=True).encode("utf-8")
        sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
        sys.stdout.buffer.flush()

    opened = read_frame()
    sid = opened["session_id"]
    req_raw = json.dumps(opened["request"], separators=(",", ":"), sort_keys=True).encode("utf-8")
    send_frame({
        "kind": "ready",
        "sequence": 0,
        "session_id": sid,
        "initial_request_sha256": hashlib.sha256(req_raw).hexdigest(),
        "source_binding": source_binding,
        "session_work_limit": opened["session_work_limit"],
    })
    completed = 0
    while True:
        msg = read_frame()
        if msg is None:
            break
        kind = msg["kind"]
        if kind == "run":
            completed += msg["work_count"]
            send_frame({
                "kind": "completed",
                "sequence": msg["sequence"],
                "session_id": sid,
                "completed_work": msg["work_count"],
                "completed_total_work": completed,
            })
        elif kind == "finish":
            send_frame({
                "kind": "finished",
                "sequence": msg["sequence"],
                "session_id": sid,
                "completed_total_work": completed,
                "report": report_ref,
            })
            time.sleep(post_ack_sleep)
            break
    """
)


def _open_real_finish_resources(
    tmp_path: Path,
    name: str,
    post_ack_sleep_s: float,
    answer_wait_limit_ms: int,
) -> tuple[SessionResources, SessionState]:
    work_dir = tmp_path / name
    outputs_dir = work_dir / "outputs"
    outputs_dir.mkdir(parents=True)
    request_bytes = canonical_json_bytes({"verb": "forward"})
    report_bytes = canonical_json_bytes({"status": "ok"})
    (work_dir / "request.json").write_bytes(request_bytes)
    (outputs_dir / "report.json").write_bytes(report_bytes)
    source_binding: JsonObject = {"kind": "unit-test"}
    work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    outputs_fd = os.open(outputs_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    cleanup = ExitStack()
    cleanup.callback(os.close, outputs_fd)
    cleanup.callback(os.close, bundle_fd)
    cleanup.callback(os.close, work_fd)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-c",
            _CHILD_PROTOCOL_SCRIPT,
            str(post_ack_sleep_s),
            report_bytes.decode("utf-8"),
            canonical_json_bytes(source_binding).decode("utf-8"),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        plan = CompletionReadPlan(
            root_fd=work_fd,
            request=read_captured_file("request.json", work_fd, "request.json"),
            output_locations=(("outputs/report.json", outputs_fd, "report.json"),),
        )
        state = SessionState.for_request(
            request_bytes, fresh_session_id(), source_binding, work_limit=1
        )
        resources = SessionResources(
            work_fd=work_fd,
            bundle_fd=bundle_fd,
            process=proc,
            plan=plan,
            sampler=UtilizationSampler(enabled=False, observe_gpu=False),
            memory=MemorySampler(observe_graphics=False),
            exec_status=None,
            cleanup=cleanup,
            generic=False,
            completion=lambda _done, _stderr, status: {
                "status": "succeeded",
                "descendant_cleanup_status": status,
            },
            session_timeout_seconds=5.0,
            answer_wait_limit_ms=answer_wait_limit_ms,
        )
        return resources, state
    except BaseException:
        terminate_descendants(proc, {proc.pid}, terminate=True)
        cleanup.close()
        raise


@dataclass(frozen=True, slots=True)
class _FinishCase:
    name: str
    post_ack_sleep_s: float
    answer_wait_limit_ms: int
    finish_timeout_ms: int
    allow_overrun: bool = True
    slow_point_cleanup: bool = False
    session_deadline_offset_s: float = -5.0


def _run_real_active_finish(
    tmp_path: Path,
    case: _FinishCase,
    observed_states: list[SessionState] | None = None,
) -> JsonObject:
    resources, state = _open_real_finish_resources(
        tmp_path, case.name, case.post_ack_sleep_s, case.answer_wait_limit_ms
    )
    if observed_states is not None:
        observed_states.append(state)
    active: ActiveSession | None = None
    try:
        active = ActiveSession(resources, state, deadline=time.monotonic() + 5.0)
        active.start(5.0)
        active.exchange(
            {
                "command": "run",
                "work_count": 1,
                "timeout_milliseconds": 5000,
                "allow_session_overrun": case.allow_overrun,
            }
        )
        active.pipe.deadline = time.monotonic() + case.session_deadline_offset_s
        return active.exchange(
            {
                "command": "finish",
                "timeout_milliseconds": case.finish_timeout_ms,
                "allow_session_overrun": case.allow_overrun,
                "slow_point_cleanup": case.slow_point_cleanup,
            }
        )
    finally:
        if active is not None:
            active.close()
        else:
            terminate_descendants(resources.process, {resources.process.pid}, terminate=True)
            resources.cleanup.close()


def test_should_separate_finish_ack_budget_from_cleanup_drain_when_pipes_finish(
    tmp_path: Path,
) -> None:
    # Given: a warm framed child returning a valid FINISH ACK promptly (within 250 ms remaining
    # budget) and taking 450 ms to tear down cleanly before exiting 0.
    # When: ActiveSession runs slow-point overrun FINISH under an expired session deadline.
    result = _run_real_active_finish(
        tmp_path,
        _FinishCase(
            name="timely-ack-slow-teardown",
            post_ack_sleep_s=_POST_ACK_CLEANUP_SLEEP_S,
            answer_wait_limit_ms=5000,
            finish_timeout_ms=_SHORT_FINISH_TIMEOUT_MS,
            allow_overrun=True,
            slow_point_cleanup=True,
        ),
    )

    # Then: the timely FINISH ACK succeeds instead of becoming a false timeout/slow-point stop.
    assert require_object(result["acknowledgement"], "ack")["kind"] == "finished"
    assert require_object(result["ordinary_completion"], "comp")["status"] == "succeeded"

    # And: a child that hangs post-ACK past the bounded cleanup timeout on a slow-point session
    # raises BENCH_SESSION_CLEANUP_TIMEOUT (never BENCH_SESSION_TIMEOUT).
    with pytest.raises(BenchmarkError) as err_cleanup:
        _run_real_active_finish(
            tmp_path,
            _FinishCase(
                name="hung-post-ack-cleanup",
                post_ack_sleep_s=_HUNG_CLEANUP_SLEEP_S,
                answer_wait_limit_ms=_HUNG_CLEANUP_LIMIT_MS,
                finish_timeout_ms=_SHORT_FINISH_TIMEOUT_MS,
                allow_overrun=True,
                slow_point_cleanup=True,
            ),
        )
    assert err_cleanup.value.code == "BENCH_SESSION_CLEANUP_TIMEOUT"

    # And: the worker read watchdog scales with answer_wait_limit_ms only for slow-point FINISH.
    for allow_overrun, slow_cleanup, expected_watchdog in (
        (True, True, _EXPECTED_CLAMPED_FINISH_WATCHDOG_S),
        (True, False, _EXPECTED_STRICT_FINISH_WATCHDOG_S),
        (False, False, _EXPECTED_STRICT_FINISH_WATCHDOG_S),
    ):
        assert (
            _exchange_read_timeout(
                {
                    "kind": "session",
                    "command": "finish",
                    "timeout_milliseconds": 10,
                    "allow_session_overrun": allow_overrun,
                    "slow_point_cleanup": slow_cleanup,
                },
                answer_wait_limit_ms=3_600_000,
            )
            == expected_watchdog
        )
    sequential_watchdog = _exchange_read_timeout(
        {
            "kind": "session",
            "command": "finish",
            "timeout_milliseconds": _SEQUENTIAL_FINISH_PHASE_MS,
            "allow_session_overrun": True,
            "slow_point_cleanup": True,
        },
        answer_wait_limit_ms=_SEQUENTIAL_FINISH_PHASE_MS,
    )
    assert sequential_watchdog == _EXPECTED_SEQUENTIAL_FINISH_WATCHDOG_S
    assert sequential_watchdog > _VALID_SEQUENTIAL_FINISH_TOTAL_S


@pytest.mark.parametrize(
    ("name", "finish_timeout_ms", "session_deadline_offset_s", "allow_overrun"),
    [
        pytest.param(
            "strict-session-deadline", 5000, _STRICT_SESSION_REMAINING_S, False, id="session"
        ),
        pytest.param("strict-command-timeout", _SHORT_FINISH_TIMEOUT_MS, 60.0, False, id="command"),
        pytest.param(
            "non-slow-train-finish",
            _SHORT_FINISH_TIMEOUT_MS,
            -5.0,
            True,
            id="non-slow-train",
        ),
    ],
)
def test_should_enforce_strict_finish_cleanup_deadline_when_slow_cleanup_is_disabled(
    tmp_path: Path,
    name: str,
    finish_timeout_ms: int,
    session_deadline_offset_s: float,
    allow_overrun: bool,
) -> None:
    # Given: a forward or non-slow train session with a long 60 s answer wait limit, whose child
    # completes RUN, ACKs FINISH promptly, and then hangs for 5 s with pipes open.
    observed_states: list[SessionState] = []
    started = time.monotonic()
    # When: FINISH runs without slow_point_cleanup.
    with pytest.raises(BenchmarkError) as err_strict:
        _run_real_active_finish(
            tmp_path,
            _FinishCase(
                name=name,
                post_ack_sleep_s=_HUNG_CLEANUP_SLEEP_S,
                answer_wait_limit_ms=60_000,
                finish_timeout_ms=finish_timeout_ms,
                allow_overrun=allow_overrun,
                slow_point_cleanup=False,
                session_deadline_offset_s=session_deadline_offset_s,
            ),
            observed_states=observed_states,
        )
    elapsed = time.monotonic() - started
    # Then: RUN succeeded, FINISH ACK arrived, and post-ACK cleanup timed out promptly under the
    # strict FINISH limit rather than holding the machine for answer_wait_limit_ms.
    assert observed_states[0].completed_work == 1
    assert observed_states[0].finished is True
    assert err_strict.value.code == "BENCH_SESSION_TIMEOUT"
    assert elapsed < _STRICT_CLEANUP_WALL_CAP_S
