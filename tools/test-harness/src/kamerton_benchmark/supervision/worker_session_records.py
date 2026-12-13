"""Session timeout helpers and ack/terminal record builders for ActiveSession."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass

from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_integer, sha256_bytes
from ..machine.measurement_memory_observer import MemorySampler
from ..models import WORKER_RESPONSE_SCHEMA
from ..ordinary.ordinary_session import SessionState
from ..publication.wall_observation import (
    SESSION_BASIS,
    SESSION_LOAD_BASIS,
    SESSION_PREPARATION_BASIS,
    observe_wall,
)
from ..storage.completion_bytes import CompletedBytes, CompletionReadPlan
from ..streams import write_stream_record
from .process_supervision import GuardExecStatus, UtilizationSampler
from .session_evidence import stderr_reference
from .session_io import (
    MAXIMUM_POINT_REMAINING_MS,
    MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS,
    SessionExchange,
    SessionPipe,
    maximum_session_timeout_seconds,
)


@dataclass(frozen=True)
class SessionResources:
    work_fd: int
    bundle_fd: int
    process: subprocess.Popen[bytes]
    plan: CompletionReadPlan
    sampler: UtilizationSampler
    memory: MemorySampler
    exec_status: GuardExecStatus | None
    cleanup: ExitStack
    generic: bool
    completion: Callable[[CompletedBytes, bytes, str], JsonObject]
    preparation_started_ns: int | None = None
    launch_started_ns: int | None = None
    session_timeout_seconds: float | None = None
    answer_wait_limit_ms: int = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
    compile_cache_isolation: JsonObject | None = None


def apply_point_deadlines(pipe: SessionPipe, request: JsonObject) -> None:
    if "point_deadline_monotonic_ns" in request:
        cmd_abs_deadline = (
            require_integer(
                request["point_deadline_monotonic_ns"],
                1,
                (1 << 63) - 1,
                "point deadline monotonic ns",
            )
            / 1_000_000_000
        )
        pipe.point_deadline = (
            cmd_abs_deadline
            if pipe.point_deadline is None
            else min(pipe.point_deadline, cmd_abs_deadline)
        )
    if "point_remaining_milliseconds" in request:
        point_rem_ms = require_integer(
            request["point_remaining_milliseconds"],
            1,
            MAXIMUM_POINT_REMAINING_MS,
            "point remaining timeout",
        )
        cmd_point_deadline = time.monotonic() + point_rem_ms / 1000
        pipe.point_deadline = (
            cmd_point_deadline
            if pipe.point_deadline is None
            else min(pipe.point_deadline, cmd_point_deadline)
        )


def exchange_timeout_seconds(
    resources: SessionResources | None,
    kind: str,
    count: JsonValue,
    request: JsonObject,
    *,
    allow_overrun: bool,
) -> tuple[float, int]:
    raw_timeout = request["timeout_milliseconds"]
    if raw_timeout is None:
        raise BenchmarkError(
            "BENCH_SESSION_ORDER",
            "session commands require a finite timeout_milliseconds",
        )
    answer_wait_ms = (
        MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS if resources is None else resources.answer_wait_limit_ms
    )
    max_timeout = (
        answer_wait_ms
        if kind in {"open", "finish"}
        else maximum_session_timeout_seconds(
            kind, work_count=count, allow_session_overrun=allow_overrun
        )
        * 1000
    )
    return require_integer(raw_timeout, 1, max_timeout, "timeout") / 1000, answer_wait_ms


def build_ack_record(
    session: tuple[SessionResources, SessionState],
    exchange: SessionExchange,
    ack: JsonObject,
    *,
    status: tuple[bytes, str | None],
    observations: tuple[JsonObject | None, JsonObject | None],
) -> JsonObject:
    resources, state = session
    errors, terminal_status = status
    cpu_time, steady_memory = observations
    sequence = state.sequence
    record: JsonObject = {
        "schema": WORKER_RESPONSE_SCHEMA,
        "kind": "session_ack",
        "acknowledgement": ack,
        "duration_ns": exchange.duration_ns,
        "wall_observation": observe_wall(exchange.started_ns, exchange.completed_ns, SESSION_BASIS),
        "session_binding": {
            "session_id": state.session_id,
            "initial_request_sha256": state.request_sha256,
            **({"source_binding": state.source_binding} if sequence == 0 else {}),
        },
        "stderr": stderr_reference(errors),
        "completed_total_work": state.completed_work,
        "utilization": resources.sampler.finish() if terminal_status is not None else None,
        "descendant_cleanup_status": terminal_status,
    }
    if cpu_time is not None:
        record["engine_cpu_time"] = cpu_time
    if steady_memory is not None:
        record["steady_step_memory"] = steady_memory
    if sequence == 0 and resources.preparation_started_ns is not None:
        record["preparation_wall_observation"] = observe_wall(
            resources.preparation_started_ns, exchange.completed_ns, SESSION_PREPARATION_BASIS
        )
    if sequence == 0 and resources.launch_started_ns is not None:
        record["load_wall_observation"] = observe_wall(
            resources.launch_started_ns, exchange.completed_ns, SESSION_LOAD_BASIS
        )
    if sequence == 0 and resources.compile_cache_isolation is not None:
        record["compile_cache_isolation"] = resources.compile_cache_isolation
    return record


def build_terminal_record(
    session: tuple[SessionResources, SessionState],
    *,
    failure: tuple[str, str, bool],
    exits: tuple[int | None, int | None],
    stderr_info: tuple[str, bytes, bytes],
    terminal_status: str | None,
) -> JsonObject:
    resources, state = session
    code, message, valid_failed_report = failure
    native_exit, cleanup_exit = exits
    path, delta_errors, full_stderr = stderr_info
    return {
        "schema": WORKER_RESPONSE_SCHEMA,
        "kind": "session_terminal",
        "status": "failed",
        "code": code,
        "message": message,
        "exit_code": native_exit,
        "cleanup_exit_code": cleanup_exit,
        "has_valid_failed_report": valid_failed_report,
        "completed_total_work": state.completed_work,
        "attempted_total_work": state.attempted_work,
        "ordinary_completion": {
            "schema": WORKER_RESPONSE_SCHEMA,
            "kind": "error",
            "status": "failed",
            "code": code,
            "message": message,
            "exit_code": native_exit,
            "descendant_cleanup_status": terminal_status,
            "duration_ns": None,
            "timing_scope": "untimed_functional_protocol_smoke",
            "stdout": write_stream_record(resources.work_fd, b""),
            "stderr": write_stream_record(resources.work_fd, full_stderr),
            "utilization": resources.sampler.finish(),
            "memory_observation": resources.memory.finish(),
        },
        "session_binding": {
            "session_id": state.session_id,
            "initial_request_sha256": state.request_sha256,
            "source_binding": state.source_binding,
        },
        "stderr": {
            "path": path,
            "byte_count": len(delta_errors),
            "sha256": sha256_bytes(delta_errors),
        },
        "descendant_cleanup_status": terminal_status,
    }


__all__ = [
    "SessionResources",
    "apply_point_deadlines",
    "build_ack_record",
    "build_terminal_record",
    "exchange_timeout_seconds",
]
