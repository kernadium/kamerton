"""Ordinary-session lifetime inside the existing worker's supervised process tree."""

from __future__ import annotations

import os
import resource
import subprocess
import time
from contextlib import suppress
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_integer,
    require_string,
    write_new_at,
)
from ..machine.steady_step_memory import SteadyStepMemoryObserver
from ..ordinary.ordinary_session import (
    SessionState,
    decode_body,
    encode_frame,
    open_body,
    verify_finished_report,
)
from .engine_cpu_time import interval_cpu_time, read_engine_tree
from .engine_failure import classify_engine_failure, inspect_reported_failure
from .process_supervision import (
    CLEAN_DESCENDANTS_STATUS,
    CLEANUP_FAILED_STATUS,
    _descendants_of,
    reap_process,
    terminate_descendants,
)
from .session_evidence import ExchangeBytes, SessionEvidenceWriter
from .session_io import SessionExchange, SessionPipe
from .worker_session_records import (
    SessionResources,
)
from .worker_session_records import (
    apply_point_deadlines as _apply_point_deadlines,
)
from .worker_session_records import (
    build_ack_record as _build_ack_record,
)
from .worker_session_records import (
    build_terminal_record as _build_terminal_record,
)
from .worker_session_records import (
    exchange_timeout_seconds as _exchange_timeout_seconds,
)


class ActiveSession:
    """A single admitted native child; no new scheduler, numerical path or identity algorithm."""

    def __init__(
        self,
        resources: SessionResources,
        state: SessionState,
        deadline: float,
        *,
        point_deadline: float | None = None,
    ) -> None:
        self.resources = resources
        self.state = state
        self._controller = os.getppid()
        self._tracked = {resources.process.pid}
        self._closed = False
        self._terminal_status: str | None = None
        self._retained_stderr_bytes = 0
        self._steady_memory: SteadyStepMemoryObserver | None = None
        self._evidence = SessionEvidenceWriter(resources.work_fd)
        self.pipe = SessionPipe(
            resources.process,
            cancelled=self._cancelled,
            poll=self._poll,
            deadline=deadline,
            point_deadline=point_deadline,
        )

    def _cancelled(self) -> bool:
        return (
            os.getppid() != self._controller
            or self._controller == 1
            or Path(f"/proc/self/fd/{self.resources.bundle_fd}/cancel.json").exists()
        )

    def _reaped(self, pid: int, usage: resource.struct_rusage) -> None:
        if pid == self.resources.process.pid:
            status = self.resources.exec_status
            floor = status.floor_kb() if status is not None else None
            self.resources.memory.reaped(pid, usage, preexec_floor_kb=floor)
            self.resources.sampler.owned_root_reaped()

    def _poll(self) -> None:
        self._tracked.update(_descendants_of(self.resources.process.pid))
        self.resources.sampler.poll()
        status = self.resources.exec_status
        if status is not None and status.started():
            self.resources.memory.poll(self._tracked)
        if self._steady_memory is not None:
            self._steady_memory.poll_measured_run(self._tracked)
        reap_process(self.resources.process, self._reaped)

    def start(self, timeout_seconds: float) -> JsonObject:
        body = open_body(
            self.resources.plan.request.payload, self.state.session_id, self.state.work_limit
        )
        response = self.pipe.exchange(encode_frame(body), timeout_seconds)
        ack = decode_body(response.body)
        self.state.accept_ready(ack)
        if self.resources.session_timeout_seconds is not None:
            self.pipe.deadline = time.monotonic() + self.resources.session_timeout_seconds
        return self._record(body, response, ack)

    def _run_pipe_exchange(
        self,
        kind: str,
        frame: bytes,
        request: JsonObject,
        *,
        timing: tuple[float, bool, float | None],
    ) -> tuple[SessionExchange, JsonObject | None, JsonObject | None]:
        timeout, allow_overrun, deadline = timing
        steady = (
            SteadyStepMemoryObserver(observe_gpu=bool(request.get("observe_gpu_memory", False)))
            if kind == "run" and bool(request.get("observe_steady_memory", False))
            else None
        )
        # Engine CPU and steady-step memory setup sit outside the RUN clock.
        cpu_before = read_engine_tree(self.resources.process.pid) if kind == "run" else None
        if steady is not None:
            self._tracked.update(_descendants_of(self.resources.process.pid))
            steady.begin_measured_run(self._tracked)
            self._steady_memory = steady
        try:
            response = self.pipe.exchange(
                frame,
                timeout,
                close_input=kind == "finish",
                ignore_session_deadline=allow_overrun,
                deadline=deadline,
            )
        finally:
            if steady is not None:
                self._steady_memory = None
                self._tracked.update(_descendants_of(self.resources.process.pid))
                steady.end_measured_run(self._tracked)
        cpu_time = (
            None
            if cpu_before is None
            else interval_cpu_time(cpu_before, read_engine_tree(self.resources.process.pid))
        )
        return response, cpu_time, None if steady is None else steady.document()

    def _finish_exchange(
        self,
        ack: JsonObject,
        *,
        timing: tuple[float, int, float | None],
        flags: tuple[bool, bool],
    ) -> JsonObject:
        timeout, answer_wait_ms, finish_deadline = timing
        allow_overrun, slow_point_cleanup = flags
        if allow_overrun and slow_point_cleanup:
            self.pipe.wait_terminal_exit(
                answer_wait_ms / 1000,
                ignore_session_deadline=True,
                timeout_code="BENCH_SESSION_CLEANUP_TIMEOUT",
            )
        else:
            self.pipe.wait_terminal_exit(
                timeout,
                ignore_session_deadline=allow_overrun,
                timeout_code="BENCH_SESSION_TIMEOUT",
                deadline=finish_deadline,
            )
        self._poll()
        self._join(terminate=False)
        if self.resources.process.returncode != 0:
            raise BenchmarkError("BENCH_SESSION_ENGINE_EXIT", "ordinary session did not exit0")
        completed = self.resources.plan.consume()
        try:
            report_file = next(
                file for file in completed.files if file.path == "outputs/report.json"
            )
            verify_finished_report(ack, report_file.payload)
            return self.resources.completion(
                completed, bytes(self.pipe.stderr), str(self._terminal_status)
            )
        finally:
            completed.close()

    def exchange(self, request: JsonObject) -> JsonObject:
        if self._closed:
            raise BenchmarkError("BENCH_SESSION_ORDER", "ordinary session already closed")
        kind = require_string(request["command"], "session command")
        count = request.get("work_count")
        frame = self.state.command(
            kind,
            require_integer(count, 1, self.state.work_limit, "RUN work") if kind == "run" else None,
        )
        allow_overrun = request.get("allow_session_overrun") is True
        slow_point_cleanup = request.get("slow_point_cleanup") is True
        timeout, answer_wait_ms = _exchange_timeout_seconds(
            getattr(self, "resources", None), kind, count, request, allow_overrun=allow_overrun
        )
        _apply_point_deadlines(self.pipe, request)
        finish_deadline = (
            self.pipe._deadline_for(timeout, ignore_session_deadline=allow_overrun)
            if kind == "finish"
            else None
        )
        response, cpu_time, steady_memory = self._run_pipe_exchange(
            kind, frame, request, timing=(timeout, allow_overrun, finish_deadline)
        )
        ack = decode_body(response.body)
        self.state.acknowledge(ack)
        completion = (
            self._finish_exchange(
                ack,
                timing=(timeout, answer_wait_ms, finish_deadline),
                flags=(allow_overrun, slow_point_cleanup),
            )
            if kind == "finish"
            else None
        )
        result = self._record(frame[4:], response, ack, (cpu_time, steady_memory))
        if completion is not None:
            result["ordinary_completion"] = completion
            write_new_at(
                self.resources.work_fd, "session-completion.json", canonical_json_bytes(completion)
            )
            self.close()
        return result

    def _record(
        self,
        sent: bytes,
        exchange: SessionExchange,
        ack: JsonObject,
        observations: tuple[JsonObject | None, JsonObject | None] = (None, None),
    ) -> JsonObject:
        errors = bytes(self.pipe.stderr[self._retained_stderr_bytes :])
        self._retained_stderr_bytes = len(self.pipe.stderr)
        record = _build_ack_record(
            (self.resources, self.state),
            exchange,
            ack,
            status=(errors, self._terminal_status),
            observations=observations,
        )
        self._evidence.append(
            ExchangeBytes(encode_frame(sent), encode_frame(exchange.body), errors), record
        )
        return record

    def _join(self, *, terminate: bool) -> None:
        if self._terminal_status is None:
            self._terminal_status = terminate_descendants(
                self.resources.process,
                self._tracked,
                terminate=terminate,
                observe_reaped=self._reaped,
            )
        if self._terminal_status == CLEANUP_FAILED_STATUS:
            raise BenchmarkError(
                "BENCH_DESCENDANT_CLEANUP",
                "engine processes did not exit after stop; locks kept held and run ended; "
                "a person is needed",
            )
        if not terminate and self._terminal_status != CLEAN_DESCENDANTS_STATUS:
            raise BenchmarkError(
                "BENCH_SESSION_ENGINE_EXIT",
                "ordinary session left live descendants after FINISH; all were terminated",
            )

    def _close_resources(self) -> None:
        self._evidence.close()
        self.pipe.close()
        for stream in (
            self.resources.process.stdin,
            self.resources.process.stdout,
            self.resources.process.stderr,
        ):
            if stream is not None:
                stream.close()
        self.resources.cleanup.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._join(terminate=not self.state.finished)
        finally:
            self._close_resources()

    def _observe_native_exit(self) -> int | None:
        """Capture any already-reaped native exit before supervisor cleanup signals the child."""
        raw_exit = getattr(self.resources.process, "returncode", None)
        if raw_exit is None and isinstance(self.resources.process, subprocess.Popen):
            reap_process(self.resources.process, self._reaped)
            raw_exit = self.resources.process.returncode
        return raw_exit if type(raw_exit) is int else None

    def fail(self, error: BenchmarkError) -> JsonObject:
        self.state.finished = False
        self._closed = True
        try:
            if error.code in {"BENCH_SESSION_EOF", "BENCH_SESSION_IO"}:
                with suppress(BenchmarkError):
                    self.pipe.wait_terminal_exit(1.0)
            native_exit = self._observe_native_exit()
            self._join(terminate=True)
            raw_cleanup = getattr(self.resources.process, "returncode", None)
            cleanup_exit = raw_cleanup if native_exit is None and type(raw_cleanup) is int else None
            errors = bytes(self.pipe.stderr[self._retained_stderr_bytes :])
            path = "session-terminal-stderr.bin"
            write_new_at(self.resources.work_fd, path, errors)
            reported = inspect_reported_failure(
                self.resources.work_fd,
                expected_exit_code=native_exit,
            )
            code, message = classify_engine_failure(
                error.code, str(error), native_exit, bytes(self.pipe.stderr), reported
            )
            record = _build_terminal_record(
                (self.resources, self.state),
                failure=(code, message, reported.valid_failed_report),
                exits=(native_exit, cleanup_exit),
                stderr_info=(path, errors, bytes(self.pipe.stderr)),
                terminal_status=self._terminal_status,
            )
            write_new_at(
                self.resources.work_fd, "session-terminal.json", canonical_json_bytes(record)
            )
            return record
        finally:
            self._close_resources()


__all__ = ["ActiveSession", "SessionResources"]
