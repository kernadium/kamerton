"""Narrow client for the existing worker's ordinary-session commands."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object, require_string
from ..machine.measurement_memory import publish_memory_response
from ..ordinary.ordinary_session import fresh_session_id
from ..time_budget.time_budget_core import (
    MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
    remaining_point_ms,
)
from .session_io import (
    MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS,
    maximum_session_timeout_seconds,
)


@dataclass(frozen=True)
class SessionDeclaration:
    work_directory: str
    operation: str
    timeout_seconds: int
    work_limit: int
    source_binding: JsonObject
    source_binding_reference: JsonObject
    # Time-budget forward and cyclic train sessions: FINISH the actual positive prefix.
    positive_prefix: bool = False
    open_timeout_seconds: int | None = None
    answer_wait_limit_seconds: int = MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
    point_deadline_ns: int | None = None


class OrdinarySessionClient:
    """One session on a WorkerClient; every actual timer/supervisor remains outside the engine."""

    def __init__(
        self,
        exchange: Callable[[JsonObject], JsonObject],
        declaration: SessionDeclaration,
        launch: JsonObject,
        bundle_root: Path,
    ) -> None:
        self._exchange = exchange
        self._bundle_root = bundle_root
        self.declaration = declaration
        self._point_deadline_ns = declaration.point_deadline_ns
        self._finished = False
        self.last_response: JsonObject | None = None
        self._answer_wait_limit_seconds = require_integer(
            declaration.answer_wait_limit_seconds,
            1,
            MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
            "answer wait limit",
        )
        timeout = require_integer(
            declaration.timeout_seconds,
            1,
            MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS,
            "session timeout",
        )
        self._timeout_ms = timeout * 1000
        open_timeout_ms = (
            self._timeout_ms
            if declaration.open_timeout_seconds is None
            else require_integer(
                declaration.open_timeout_seconds,
                1,
                self._answer_wait_limit_seconds,
                "open timeout",
            )
            * 1000
        )
        point_remaining_ms = remaining_point_ms(self._point_deadline_ns)
        if point_remaining_ms is not None:
            open_timeout_ms = min(open_timeout_ms, point_remaining_ms)
        answer_wait_field: JsonObject = (
            {"answer_wait_limit_milliseconds": self._answer_wait_limit_seconds * 1000}
            if self._answer_wait_limit_seconds != MAXIMUM_STANDARD_COMMAND_TIMEOUT_SECONDS
            else {}
        )
        point_field: JsonObject = (
            {
                "point_remaining_milliseconds": point_remaining_ms,
                "point_deadline_monotonic_ns": self._point_deadline_ns,
            }
            if point_remaining_ms is not None and self._point_deadline_ns is not None
            else {}
        )
        self.session_id = fresh_session_id()
        self.ready = self._invoke(
            {
                "kind": "session",
                "command": "open",
                "work_directory": declaration.work_directory,
                "operation": declaration.operation,
                "timeout_milliseconds": open_timeout_ms,
                **(
                    {"session_timeout_milliseconds": self._timeout_ms}
                    if declaration.open_timeout_seconds is not None
                    else {}
                ),
                **answer_wait_field,
                **point_field,
                "session_work_limit": declaration.work_limit,
                "session_id": self.session_id,
                "source_binding": declaration.source_binding,
                "source_binding_reference": declaration.source_binding_reference,
                **({"finish_rule": "positive_prefix"} if declaration.positive_prefix else {}),
                **launch,
            }
        )

    def _invoke(self, request: JsonObject) -> JsonObject:
        if self._finished:
            raise BenchmarkError("BENCH_SESSION_ORDER", "ordinary session already terminal")
        try:
            response = self._exchange(request)
        except BenchmarkError:
            self._finished = True
            raise
        self.last_response = response
        if response["kind"] == "session_terminal":
            self._finished = True
            completion = require_object(
                response["ordinary_completion"], "failed ordinary completion"
            )
            publish_memory_response(self._bundle_root, self.declaration.work_directory, completion)
            raw_exit = response.get("exit_code")
            exit_status = raw_exit if type(raw_exit) is int else None
            raise BenchmarkError(
                require_string(response["code"], "session error"),
                require_string(response["message"], "session failure"),
                exit_status=exit_status,
                has_valid_failed_report=response.get("has_valid_failed_report") is True,
            )
        if response["kind"] != "session_ack":
            raise BenchmarkError("BENCH_SESSION_PROTOCOL", "worker did not retain a session ack")
        return response

    def _command(
        self,
        command: str,
        count: int | None = None,
        *,
        timeout_seconds: int | None = None,
        timeout_milliseconds: int | None = None,
        extra: JsonObject | None = None,
    ) -> JsonObject:
        if timeout_seconds is not None and timeout_milliseconds is not None:
            raise BenchmarkError(
                "BENCH_SESSION_ORDER",
                "command timeout must specify seconds or milliseconds, not both",
            )
        max_timeout = maximum_session_timeout_seconds(
            command,
            work_count=count,
            allow_session_overrun=(extra or {}).get("allow_session_overrun", False),
            answer_wait_limit_seconds=self._answer_wait_limit_seconds,
        )
        if timeout_milliseconds is not None:
            timeout_ms = require_integer(
                timeout_milliseconds, 1, max_timeout * 1000, "command timeout"
            )
        elif timeout_seconds is not None:
            timeout_ms = require_integer(timeout_seconds, 1, max_timeout, "command timeout") * 1000
        else:
            timeout_ms = self._timeout_ms
        point_field: JsonObject = {}
        if command != "abort" and self._point_deadline_ns is not None:
            point_rem_ms = remaining_point_ms(self._point_deadline_ns)
            if point_rem_ms is not None:
                timeout_ms = min(timeout_ms, point_rem_ms)
                point_field["point_remaining_milliseconds"] = point_rem_ms
                point_field["point_deadline_monotonic_ns"] = self._point_deadline_ns
        return self._invoke(
            {
                "kind": "session",
                "command": command,
                "timeout_milliseconds": timeout_ms,
                **point_field,
                **({"work_count": count} if count is not None else {}),
                **(extra or {}),
            }
        )

    def empty(self) -> JsonObject:
        """Raw empty roundtrip; the caller must never subtract it."""
        return self._command("empty")

    @staticmethod
    def _run_extra(
        observe_steady_memory: bool,
        observe_gpu_memory: bool,
        allow_session_overrun: bool,
    ) -> JsonObject:
        extra: JsonObject = {}
        if observe_steady_memory:
            extra["observe_steady_memory"] = True
            if observe_gpu_memory:
                extra["observe_gpu_memory"] = True
        elif observe_gpu_memory:
            raise BenchmarkError(
                "BENCH_SESSION_ORDER", "GPU steady memory requires observe_steady_memory"
            )
        if allow_session_overrun:
            extra["allow_session_overrun"] = True
        return extra

    def run(
        self,
        work_count: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        timeout_seconds: int | None = None,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        extra = self._run_extra(observe_steady_memory, observe_gpu_memory, allow_session_overrun)
        return self._command("run", work_count, timeout_seconds=timeout_seconds, extra=extra)

    def run_with_timeout_ms(
        self,
        work_count: int,
        timeout_milliseconds: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        """Run work_count steps with exact millisecond timeout precision."""
        extra = self._run_extra(observe_steady_memory, observe_gpu_memory, allow_session_overrun)
        return self._command(
            "run", work_count, timeout_milliseconds=timeout_milliseconds, extra=extra
        )

    def finish(
        self,
        *,
        timeout_seconds: int | None = None,
        timeout_milliseconds: int | None = None,
        allow_session_overrun: bool = False,
        slow_point_cleanup: bool = False,
    ) -> JsonObject:
        if slow_point_cleanup and not allow_session_overrun:
            raise BenchmarkError(
                "BENCH_SESSION_ORDER", "slow_point_cleanup requires allow_session_overrun"
            )
        extra: JsonObject = {}
        if allow_session_overrun:
            extra["allow_session_overrun"] = True
        if slow_point_cleanup:
            extra["slow_point_cleanup"] = True
        result = self._command(
            "finish",
            timeout_seconds=timeout_seconds,
            timeout_milliseconds=timeout_milliseconds,
            extra=extra,
        )
        self._finished = True
        completion = require_object(result["ordinary_completion"], "ordinary completion")
        if "memory_observation" in completion:
            publish_memory_response(self._bundle_root, self.declaration.work_directory, completion)
        if completion.get("status") != "succeeded":
            raise BenchmarkError(
                str(completion.get("code", "BENCH_SESSION_COMPLETION")),
                str(completion.get("message", "ordinary completion failed")),
            )
        return result

    def close(self) -> None:
        if not self._finished:
            # Private supervisor control, not a successful FINISH or new engine verb.
            try:
                self._command("abort")
            except BenchmarkError as error:
                if error.code != "BENCH_CANCELLED":
                    raise
            finally:
                self._finished = True

    def __enter__(self) -> OrdinarySessionClient:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()
