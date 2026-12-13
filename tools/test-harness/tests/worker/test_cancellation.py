"""Cancellation, deadlines and descendant cleanup through the ordinary worker seams."""

from __future__ import annotations

import fcntl
import io
import os
import selectors
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from benchmark_worker_support import (
    _blocked_exchange_client,
    _launch_blocked_counter_process,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    canonical_json_bytes,
)
from kamerton_benchmark.models import WORKER_RESPONSE_SCHEMA
from kamerton_benchmark.supervision import worker, worker_monitor
from kamerton_benchmark.supervision.worker_monitor import read_response, stop_supervisor

_GRACE_REPLY_POLL = 3
_EXPECTED_CLEANUP_SECONDS = 15


@pytest.mark.parametrize(
    "cancelled", [pytest.param(False, id="timeout"), pytest.param(True, id="cancel")]
)
def test_should_reap_locked_tree_when_diagnostic_counter_read_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    # Given: the real adopter supervises a fake worker blocked in the existing counter reader.
    fifo, pid_file, lock_path = tmp_path / "counter", tmp_path / "child.pid", tmp_path / "lock"
    os.mkfifo(fifo)
    descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    process = _launch_blocked_counter_process(fifo, pid_file, descriptor)
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    observers = ThreadPoolExecutor(max_workers=2)
    try:
        assert read_response(process, 5, lambda: False) == b'{"ready":true}\n'
        os.close(descriptor)
        descriptor = -1
        child_pid = int(pid_file.read_text())
        client = _blocked_exchange_client(process, tmp_path, monkeypatch)
        if cancelled:
            (tmp_path / "cancel.json").write_bytes(b"{}")

        def observe_lock() -> int:
            observations = 0
            deadline = time.monotonic() + 15
            while Path(f"/proc/{child_pid}").exists() and time.monotonic() < deadline:
                with lock_path.open("rb") as lock, pytest.raises(BlockingIOError):
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                observations += 1
                time.sleep(0.02)
            return observations

        # When: an actual blocked read reaches cancellation or its bounded exchange deadline.
        observed_lock = observers.submit(observe_lock)
        exchange = observers.submit(
            client._exchange, {"kind": "execute", "timeout_milliseconds": 3000}
        )
        with pytest.raises(BenchmarkError) as refused:
            exchange.result(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
        locked_observations = observed_lock.result(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
        # Then: the diagnostic/worker fault is distinct, and locks outlive owned-child cleanup.
        assert client._stopped_for_fault is True and refused.value.code == (
            "BENCH_CANCELLED" if cancelled else "BENCH_WORKER_TIMEOUT"
        )
        assert process.poll() == 1 and not Path(f"/proc/{child_pid}").exists()
        assert locked_observations > 0
        assert foreign.poll() is None
        with lock_path.open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        if descriptor != -1:
            os.close(descriptor)
        try:
            stop_supervisor(process)
        finally:
            # A reverted blocking readline is externally bounded above and unblocked by cleanup.
            observers.shutdown(wait=True, cancel_futures=True)
            foreign.terminate()
            foreign.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()


@pytest.mark.parametrize(
    "kind,milliseconds,expectation",
    [
        pytest.param("ping", 0, (5, False), id="ping"),
        pytest.param("execute", 0, (15, True), id="zero_plus_cleanup"),
        pytest.param("execute", 3000, (18, True), id="engine_plus_cleanup"),
    ],
)
def test_should_bind_exchange_deadline_and_cancel_when_actual_client_dispatches_request(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    milliseconds: int,
    expectation: tuple[int, bool],
) -> None:
    # Given: an existing client with fake streams, and a real cancellation pathname.
    client = worker.WorkerClient.__new__(worker.WorkerClient)
    client._process = cast(subprocess.Popen[bytes], SimpleNamespace(poll=lambda: None))
    client._input = io.BytesIO()
    client._bundle_root = tmp_path
    client._stopped_for_fault = False
    (tmp_path / "cancel.json").write_bytes(b"{}")
    observations: list[tuple[float, bool]] = []

    def response(
        process: subprocess.Popen[bytes], seconds: float, predicate: Callable[[], bool]
    ) -> bytes:
        assert process is client._process
        observations.append((seconds, predicate()))
        return canonical_json_bytes({"schema": WORKER_RESPONSE_SCHEMA, "kind": "pong"}) + b"\n"

    monkeypatch.setattr(worker, "read_response", response)
    # When: the actual exchange method derives the bound and request-specific cancellation guard.
    actual = client._exchange({"kind": kind, "timeout_milliseconds": milliseconds})
    # Then: engine timeout plus15s cleanup stays exact, and nonexecute requests cannot cancel.
    assert observations == [expectation]
    assert actual["kind"] == "pong" and client._stopped_for_fault is False


@pytest.mark.parametrize(
    "reply", [pytest.param(True, id="joined_reply"), pytest.param(False, id="grace_expired")]
)
def test_should_allow_joined_reply_during_grace_when_exchange_is_cancelled(
    monkeypatch: pytest.MonkeyPatch, reply: bool
) -> None:
    # Given: a cancelled exchange with an engine deadline100s and a ready-but-delayed pipe reply.
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b'{"joined":true}\n')
    os.close(write_fd)
    clock = iter((0.0, 1.0, 10.0, 15.0 if reply else 16.0))
    monkeypatch.setattr(worker_monitor, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    stopped: list[object] = []
    monkeypatch.setattr(worker_monitor, "stop_supervisor", stopped.append)

    class DelayedSelector:
        def __init__(self) -> None:
            self.calls = 0

        def __enter__(self) -> DelayedSelector:
            return self

        def __exit__(self, *_args: object) -> None:
            pass

        def register(self, *_args: object) -> None:
            pass

        def select(self, *, timeout: float) -> list[tuple[object, int]]:
            assert timeout > 0
            self.calls += 1
            return [(object(), 1)] if self.calls == _GRACE_REPLY_POLL else []

    monkeypatch.setattr(selectors, "DefaultSelector", DelayedSelector)
    with os.fdopen(read_fd, "rb") as stream:
        process = cast(subprocess.Popen[bytes], SimpleNamespace(stdout=stream))
        # When: the existing selector reader reaches14s of grace, or its exact15s boundary.
        if reply:
            observed: bytes | str = read_response(process, 100, lambda: True)
        else:
            with pytest.raises(BenchmarkError) as refused:
                read_response(process, 100, lambda: True)
            observed = refused.value.code
    # Then: a joined response survives cancellation, but a stalled exchange stops at its bound.
    assert observed == (b'{"joined":true}\n' if reply else "BENCH_CANCELLED")
    assert stopped == ([] if reply else [process])


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param("none", id="successful_cleanup"),
        pytest.param("wait", id="cleanup_wait_timeout"),
        pytest.param("exit", id="cleanup_failure_exit"),
    ],
)
def test_should_refuse_cleanup_fault_when_existing_supervisor_stop_is_bounded(
    fault: str,
) -> None:
    # Given: a fake adopter with one explicit successful, stuck or failed cleanup outcome.
    signals: list[int] = []

    def wait(*, timeout: int) -> int:
        assert timeout == _EXPECTED_CLEANUP_SECONDS
        if fault == "wait":
            raise subprocess.TimeoutExpired("fake adopter", timeout)
        return 2 if fault == "exit" else 0

    process = cast(
        subprocess.Popen[bytes],
        SimpleNamespace(
            poll=lambda: None,
            send_signal=signals.append,
            wait=wait,
            returncode=2 if fault == "exit" else 0,
        ),
    )
    # When: the original stop seam requests cleanup and waits with its existing finite bound.
    if fault == "none":
        stop_supervisor(process)
        observed = None
    else:
        with pytest.raises(BenchmarkError) as refused:
            stop_supervisor(process)
        observed = refused.value.code
    # Then: neither wait expiry nor the adopter's failure exit is silent cleanup success.
    assert observed == (None if fault == "none" else "BENCH_DESCENDANT_CLEANUP")
    assert signals == [signal.SIGUSR1]
