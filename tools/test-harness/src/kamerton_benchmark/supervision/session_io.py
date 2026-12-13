"""Bounded duplex session pipes; stderr drains concurrently, never after an ack wait."""

from __future__ import annotations

import os
import selectors
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from typing import BinaryIO, NamedTuple, cast

from ..jsonio import BenchmarkError, require_integer
from ..ordinary.ordinary_session import FrameReader
from ..streams import MAXIMUM_STREAM_BYTES
from ..time_budget.time_budget_core import (
    DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS,
    MAXIMUM_STEP_SAFETY_LIMIT_SECONDS,
)

_READ_BYTES = 65536
# Cooperative selector wakeup granularity (10 ms) for cancellation, timeout checks, and nominal
# <=100 ms per-process GPU memory sampling during measured RUN(N).
_POLL_SECONDS = 0.01
MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS = DEFAULT_ANSWER_WAIT_LIMIT_SECONDS
MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS = MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS * 1000
MAXIMUM_ANSWER_WAIT_LIMIT_MS = MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS * 1000
MAXIMUM_POINT_REMAINING_MS = MAXIMUM_POINT_WALL_TIME_LIMIT_SECONDS * 1000


def maximum_session_timeout_seconds(
    command: str,
    *,
    work_count: object = None,
    allow_session_overrun: object = False,
    answer_wait_limit_seconds: int = MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS,
) -> int:
    """Bound OPEN/FINISH by the configured answer wait limit and overrun RUN(1) by step safety."""
    if command in {"open", "finish"}:
        return require_integer(
            answer_wait_limit_seconds,
            1,
            MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
            "answer wait limit",
        )
    if (
        command == "run"
        and type(work_count) is int
        and work_count == 1
        and allow_session_overrun is True
    ):
        return MAXIMUM_STEP_SAFETY_LIMIT_SECONDS
    return MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS


class SessionExchange(NamedTuple):
    body: bytes
    duration_ns: int
    started_ns: int
    completed_ns: int


class SessionPipe:
    """One outstanding framed exchange on the existing supervised engine child."""

    def __init__(
        self,
        process: subprocess.Popen[bytes],
        *,
        cancelled: Callable[[], bool],
        poll: Callable[[], None],
        deadline: float,
        point_deadline: float | None = None,
    ) -> None:
        if process.stdin is None or process.stdout is None or process.stderr is None:
            raise BenchmarkError("BENCH_SESSION_IO", "ordinary session pipes are missing")
        self.process = process
        self.input_fd = process.stdin.fileno()
        self.output_fd = process.stdout.fileno()
        self.error_fd = process.stderr.fileno()
        self.cancelled = cancelled
        self.poll = poll
        self.deadline = deadline
        self.point_deadline = point_deadline
        self.stderr = bytearray()
        self.reader = FrameReader()
        self._selector = selectors.DefaultSelector()
        self._selector.register(self.output_fd, selectors.EVENT_READ)
        self._selector.register(self.error_fd, selectors.EVENT_READ)
        for descriptor in (self.input_fd, self.output_fd, self.error_fd):
            os.set_blocking(descriptor, False)

    def exchange(
        self,
        framed_request: bytes,
        timeout_seconds: float,
        *,
        close_input: bool = False,
        ignore_session_deadline: bool = False,
        deadline: float | None = None,
    ) -> SessionExchange:
        """Transfer the frame while draining both outputs; never block on a pipe write."""
        resolved_deadline = self._resolve_deadline(
            timeout_seconds, ignore_session_deadline=ignore_session_deadline, deadline=deadline
        )
        started = time.perf_counter_ns()
        offset = 0
        self._selector.register(self.input_fd, selectors.EVENT_WRITE)
        try:
            while True:
                self._guard(resolved_deadline)
                for key, _mask in self._selector.select(
                    timeout=self._select_timeout(resolved_deadline)
                ):
                    if key.fd == self.input_fd:
                        offset = self._write(framed_request, offset)
                        if close_input and offset == len(framed_request):
                            cast(BinaryIO, self.process.stdin).close()
                    elif key.fd == self.error_fd:
                        self._read_stderr()
                    else:
                        body = self._read_ack()
                        if body is not None:
                            if offset != len(framed_request):
                                raise BenchmarkError(
                                    "BENCH_SESSION_ORDER",
                                    "ack arrived before the request completed",
                                )
                            now = time.monotonic()
                            if self.point_deadline is not None and now >= self.point_deadline:
                                raise BenchmarkError(
                                    "BENCH_POINT_WALL_LIMIT",
                                    "point wall-time limit reached",
                                )
                            if now >= resolved_deadline:
                                raise BenchmarkError(
                                    "BENCH_SESSION_TIMEOUT",
                                    "ordinary session deadline expired",
                                )
                            completed = time.perf_counter_ns()
                            return SessionExchange(body, completed - started, started, completed)
        finally:
            with suppress(KeyError):
                self._selector.unregister(self.input_fd)

    def _resolve_deadline(
        self,
        timeout_seconds: float,
        *,
        ignore_session_deadline: bool,
        deadline: float | None,
    ) -> float:
        if deadline is None:
            return self._deadline_for(
                timeout_seconds, ignore_session_deadline=ignore_session_deadline
            )
        return deadline if self.point_deadline is None else min(deadline, self.point_deadline)

    def _deadline_for(self, timeout_seconds: float, *, ignore_session_deadline: bool) -> float:
        command_deadline = time.monotonic() + timeout_seconds
        effective = (
            command_deadline if ignore_session_deadline else min(self.deadline, command_deadline)
        )
        if self.point_deadline is not None:
            return min(effective, self.point_deadline)
        return effective

    def _select_timeout(self, deadline: float) -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return 0.0
        return min(_POLL_SECONDS, remaining)

    def _guard(self, deadline: float, *, timeout_code: str = "BENCH_SESSION_TIMEOUT") -> None:
        self.poll()
        if self.cancelled():
            raise BenchmarkError("BENCH_CANCELLED", "ordinary session cancelled")
        now = time.monotonic()
        if self.point_deadline is not None and now >= self.point_deadline:
            raise BenchmarkError("BENCH_POINT_WALL_LIMIT", "point wall-time limit reached")
        if now >= deadline:
            raise BenchmarkError(timeout_code, "ordinary session deadline expired")

    def _write(self, frame: bytes, offset: int) -> int:
        try:
            count = os.write(self.input_fd, frame[offset:])
        except BlockingIOError:
            return offset
        except (BrokenPipeError, OSError) as error:
            raise BenchmarkError("BENCH_SESSION_IO", "ordinary session input closed") from error
        offset += count
        if offset == len(frame):
            self._selector.unregister(self.input_fd)
        return offset

    def _read_stderr(self) -> None:
        try:
            chunk = os.read(self.error_fd, _READ_BYTES)
        except BlockingIOError:
            return
        if not chunk:
            self._selector.unregister(self.error_fd)
            return
        remaining = MAXIMUM_STREAM_BYTES - len(self.stderr)
        self.stderr.extend(chunk[:remaining])
        if len(chunk) > remaining:
            raise BenchmarkError(
                "BENCH_SESSION_STREAM_LIMIT", "ordinary stderr exceeds existing cap"
            )

    def _read_ack(self) -> bytes | None:
        try:
            chunk = os.read(self.output_fd, _READ_BYTES)
        except BlockingIOError:
            return None
        if not chunk:
            self.reader.require_boundary()
            raise BenchmarkError("BENCH_SESSION_EOF", "engine exited/closed output before ack")
        frames = self.reader.feed(chunk)
        if len(frames) > 1:
            raise BenchmarkError("BENCH_SESSION_ORDER", "unsolicited extra acknowledgement")
        if frames:
            self.reader.require_boundary()
            return frames[0]
        return None

    def _finish_drain_until(self, deadline: float, *, timeout_code: str) -> None:
        while self._selector.get_map():
            self._guard(deadline, timeout_code=timeout_code)
            for key, _mask in self._selector.select(timeout=self._select_timeout(deadline)):
                if key.fd == self.error_fd:
                    self._read_stderr()
                else:
                    try:
                        chunk = os.read(self.output_fd, _READ_BYTES)
                    except BlockingIOError:
                        continue
                    if chunk:
                        raise BenchmarkError(
                            "BENCH_SESSION_FRAME", "engine output after FINISH ack"
                        )
                    self._selector.unregister(self.output_fd)
        self.reader.require_boundary()

    def close(self) -> None:
        self._selector.close()

    def wait_terminal_exit(
        self,
        timeout_seconds: float,
        *,
        ignore_session_deadline: bool = False,
        timeout_code: str = "BENCH_SESSION_TIMEOUT",
        deadline: float | None = None,
    ) -> None:
        """EOF can precede Python/native teardown; wait cleanly on one bounded deadline."""
        resolved_deadline = self._resolve_deadline(
            timeout_seconds, ignore_session_deadline=ignore_session_deadline, deadline=deadline
        )
        self._finish_drain_until(resolved_deadline, timeout_code=timeout_code)
        while self.process.returncode is None:
            self._guard(resolved_deadline, timeout_code=timeout_code)
            self._selector.select(timeout=self._select_timeout(resolved_deadline))
