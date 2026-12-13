"""Real-pipe SessionPipe select-timeout and deadline-boundary tests."""

from __future__ import annotations

import subprocess
import sys
import textwrap
import time

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.ordinary.ordinary_session import encode_frame
from kamerton_benchmark.supervision.session_io import SessionPipe

_SHORT_SELECT_TIMEOUT_S = 0.002

_ECHO_DELAY_SCRIPT = textwrap.dedent(
    """
    import struct, sys, time
    delay_s = float(sys.argv[1])
    header = sys.stdin.buffer.read(4)
    size = struct.unpack(">I", header)[0]
    body = sys.stdin.buffer.read(size)
    if delay_s > 0:
        time.sleep(delay_s)
    sys.stdout.buffer.write(struct.pack(">I", len(body)) + body)
    sys.stdout.buffer.flush()
    """
)


def test_should_bound_select_timeout_and_reject_late_ack_when_deadline_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a real framed child delaying 60 ms on a 2 ms exchange timeout.
    frame = encode_frame(b'{"ok":true}')
    with subprocess.Popen(
        [sys.executable, "-c", _ECHO_DELAY_SCRIPT, "0.06"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as slow_proc:
        pipe = SessionPipe(
            slow_proc,
            cancelled=lambda: False,
            poll=lambda: None,
            deadline=time.monotonic() + 5.0,
        )
        try:
            # When: exchanging with a 2 ms timeout while recording every selector.select timeout.
            now = time.monotonic()
            bounded = pipe._select_timeout(now + _SHORT_SELECT_TIMEOUT_S)
            assert 0.0 <= bounded <= _SHORT_SELECT_TIMEOUT_S
            assert pipe._select_timeout(now - 0.001) == 0.0
            observed_select_timeouts: list[float | None] = []
            real_select = pipe._selector.select

            def _recording_select(timeout: float | None = None) -> object:
                observed_select_timeouts.append(timeout)
                return real_select(timeout)

            monkeypatch.setattr(pipe._selector, "select", _recording_select)
            with pytest.raises(BenchmarkError) as err_late:
                pipe.exchange(frame, _SHORT_SELECT_TIMEOUT_S, ignore_session_deadline=True)
            assert err_late.value.code == "BENCH_SESSION_TIMEOUT"
            # Then: exchange passed bounded timeouts <= 2 ms (a fixed 10 ms select would fail here).
            assert observed_select_timeouts
            assert all(
                timeout is not None and 0.0 <= timeout <= _SHORT_SELECT_TIMEOUT_S
                for timeout in observed_select_timeouts
            )
        finally:
            pipe.close()
            slow_proc.kill()
            slow_proc.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)


def test_should_reject_late_ack_and_accept_timely_ack_when_deadline_boundary_is_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a valid ACK already readable on the pipe fd at an elapsed monotonic deadline.
    frame = encode_frame(b'{"ok":true}')
    with subprocess.Popen(
        [sys.executable, "-c", _ECHO_DELAY_SCRIPT, "0.0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as boundary_proc:
        pipe = SessionPipe(
            boundary_proc,
            cancelled=lambda: False,
            poll=lambda: None,
            deadline=1000.0,
        )
        try:
            real_read_ack = pipe._read_ack
            clock = [100.0]

            def _read_ack_after_deadline() -> bytes | None:
                body = real_read_ack()
                if body is not None:
                    clock[0] = 100.006
                return body

            monkeypatch.setattr(
                "kamerton_benchmark.supervision.session_io.time.monotonic", lambda: clock[0]
            )
            monkeypatch.setattr(pipe, "_read_ack", _read_ack_after_deadline)
            # When: pipe.exchange reads that ACK after the deadline has passed.
            with pytest.raises(BenchmarkError) as err_boundary:
                pipe.exchange(frame, _SHORT_SELECT_TIMEOUT_S, ignore_session_deadline=True)
            # Then: the late ACK is rejected fail-closed with BENCH_SESSION_TIMEOUT.
            assert err_boundary.value.code == "BENCH_SESSION_TIMEOUT"
        finally:
            pipe.close()
            boundary_proc.kill()
            boundary_proc.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)

    # And: a timely reply before the deadline succeeds and returns the exact body.
    with subprocess.Popen(
        [sys.executable, "-c", _ECHO_DELAY_SCRIPT, "0.0"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    ) as fast_proc:
        pipe = SessionPipe(
            fast_proc,
            cancelled=lambda: False,
            poll=lambda: None,
            deadline=time.monotonic() + 5.0,
        )
        try:
            exchanged = pipe.exchange(frame, 1.0, ignore_session_deadline=True)
            assert exchanged.body == b'{"ok":true}'
        finally:
            pipe.close()
            fast_proc.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
