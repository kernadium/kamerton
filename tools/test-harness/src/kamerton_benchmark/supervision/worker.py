# source-exception: rules=SOURCE_MODULE_SIZE; reason=Joined worker; owner=Python harness
"""Linux worker with descriptor execution, bounded drains, and descendant tracking."""

from __future__ import annotations

import ctypes
import json
import os
import resource
import signal
import stat
import subprocess
import sys
import time
from contextlib import ExitStack, suppress
from functools import partial
from pathlib import Path, PurePosixPath
from typing import BinaryIO, NamedTuple, cast

from ..comparison.trained_weights import TrainedWeightsProof
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    parse_json_bytes,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
    sha256_bytes,
    validate_relative_path,
    verify_executable_descriptor,
    write_new_at,
)
from ..machine.exclusive_gpu import (
    exclusive_gpu_child_environment,
    has_exclusive_gpu_lease,
    held_exclusive_gpu_descriptors,
)
from ..machine.measurement_memory import publish_memory_response
from ..machine.measurement_memory_observer import MemorySampler
from ..models import WORKER_RESPONSE_SCHEMA, measured_timing_scope
from ..ordinary.ordinary_session import SessionState
from ..ordinary.ordinary_train import consume_completion
from ..publication.wall_observation import ORDINARY_BASIS, observe_wall
from ..runtime.dotnet_adapters import dotnet_adapter
from ..storage.completion_bytes import CompletedBytes, CompletionReadPlan, prepare_completion
from ..storage.queue_authority import (
    adopt_authority_descriptors,
    inherited_authority_descriptors,
    record_armed_descendant,
)
from ..streams import MAXIMUM_STREAM_BYTES, write_stream_record
from .compile_cache import prepare_isolated_compile_cache
from .process_supervision import (
    CLEANUP_FAILED_STATUS,
    GuardExecStatus,
    ProcessObservations,
    UtilizationSampler,
    drain_bounded,
    terminate_descendants,
    worker_engine_pids,
)
from .session_client import OrdinarySessionClient, SessionDeclaration
from .session_io import (
    MAXIMUM_ANSWER_WAIT_LIMIT_MS,
    MAXIMUM_POINT_REMAINING_MS,
    MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS,
    maximum_session_timeout_seconds,
)
from .session_request import require_session_request_work, session_environment
from .shell_launch import ShellLaunch, authenticated_shell_launch
from .worker_guard import validated_launch_prefix
from .worker_monitor import read_response, stop_supervisor
from .worker_session import ActiveSession, SessionResources

_LINUX_PR_SET_CHILD_SUBREAPER = 36
_DIRECTORY_OPEN_FLAGS = os.O_RDONLY | os.O_CLOEXEC | os.O_DIRECTORY | os.O_NOFOLLOW
_MODULE_NAME = "kamerton_benchmark.supervision.worker_monitor"
_SERVE_ARGUMENT_COUNT = 5
_SERVE_AUTHORITY_ARGUMENT_COUNT = 6


class LaunchBinding(NamedTuple):
    engine_id: str
    prefix: tuple[str, ...] | None
    environment: dict[str, str] | None
    shell_identity: JsonObject | None = None


class ExecutableFiles(NamedTuple):
    descriptor: int
    sha256: str
    bundle: Path


class EngineInvocation(NamedTuple):
    operation: str
    executable_name: str
    timeout_milliseconds: int


class LaunchObservation(NamedTuple):
    sampler: UtilizationSampler
    prefix: tuple[str, ...] | None
    shell_launch: ShellLaunch | None = None
    memory: MemorySampler | None = None


class CapturedStreams(NamedTuple):
    stdout: bytes
    stderr: bytes


class ProcessTerminal(NamedTuple):
    outcome: str
    cleanup: str
    exit_code: int | None


class InvocationCompletion(NamedTuple):
    streams: CapturedStreams
    terminal: ProcessTerminal
    completed: CompletedBytes | None
    duration_ns: int | None
    utilization: JsonObject
    memory: JsonObject | None
    error: BenchmarkError | None
    child_affinity: JsonObject | None = None
    wall: JsonObject | None = None


class SessionCompletionOwner(NamedTuple):
    work_fd: int
    request: JsonObject
    sampler: UtilizationSampler
    memory: MemorySampler
    state: SessionState


class WorkerClient:
    def __init__(
        self,
        executable_fd: int,
        executable_sha256: str,
        bundle_root: Path,
        *,
        measure: bool = True,
        engine_id: str = "dotnet_educational",
    ) -> None:
        self._initialize(
            ExecutableFiles(descriptor=executable_fd, sha256=executable_sha256, bundle=bundle_root),
            LaunchBinding(
                engine_id=dotnet_adapter(engine_id).engine_id, prefix=None, environment=None
            ),
            measure=measure,
        )

    @classmethod
    def for_route(
        cls,
        descriptor: int,
        digest: str,
        bundle: Path,
        launch: LaunchBinding,
    ) -> WorkerClient:
        instance = cls.__new__(cls)
        instance._initialize(
            ExecutableFiles(descriptor=descriptor, sha256=digest, bundle=bundle),
            launch,
            measure=True,
        )
        return instance

    def _initialize(
        self,
        files: ExecutableFiles,
        launch: LaunchBinding,
        *,
        measure: bool,
    ) -> None:
        executable_fd, executable_sha256, bundle_root = files
        engine_id, bound_launch_prefix, closed_environment, shell_identity = launch
        self._shell_identity = shell_identity
        self._measure = measure
        self._observe_utilization = True
        self._stream_states = False
        self._bundle_root = bundle_root
        self._stopped_for_fault = False
        self._session_answer_wait_ms = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
        self._engine_id = engine_id
        self._bound_launch_prefix = bound_launch_prefix
        environment = os.environ.copy() if closed_environment is None else dict(closed_environment)
        package_root = os.fspath(Path(__file__).resolve().parents[2])
        inherited_path = environment.get("PYTHONPATH")
        if closed_environment is None:
            environment["PYTHONPATH"] = (
                package_root
                if not inherited_path
                else os.pathsep.join((package_root, inherited_path))
            )
        gpu_env = exclusive_gpu_child_environment()
        if gpu_env:
            environment.update(gpu_env)
        executable_copy = os.dup(executable_fd)
        bundle_fd = os.open(bundle_root, _DIRECTORY_OPEN_FLAGS)
        authority_fds = inherited_authority_descriptors()
        gpu_fds = held_exclusive_gpu_descriptors()
        passed_fds = tuple(dict.fromkeys((executable_copy, bundle_fd, *authority_fds, *gpu_fds)))
        try:
            self._process: subprocess.Popen[bytes] = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    _MODULE_NAME,
                    "--serve",
                    str(executable_copy),
                    executable_sha256,
                    str(bundle_fd),
                    ",".join(str(fd) for fd in authority_fds),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=environment,
                pass_fds=passed_fds,
                start_new_session=False,
            )
        finally:
            os.close(executable_copy)
            os.close(bundle_fd)
        if self._process.stdin is None or self._process.stdout is None:
            raise BenchmarkError("BENCH_WORKER_START", "worker pipes were not established")
        self._input = cast(BinaryIO, self._process.stdin)
        self._output = cast(BinaryIO, self._process.stdout)

    def ordinary_session(self, declaration: SessionDeclaration) -> OrdinarySessionClient:
        launch: JsonObject = {
            "engine_id": self._engine_id,
            "observe_utilization": self._observe_utilization,
            "stream_states": self._stream_states,
            **(
                {"launch_prefix": list(self._bound_launch_prefix)}
                if self._bound_launch_prefix is not None
                else {}
            ),
            **(
                {"shell_identity": self._shell_identity} if self._shell_identity is not None else {}
            ),
        }
        return OrdinarySessionClient(self._exchange, declaration, launch, self._bundle_root)

    def ping(self) -> JsonObject:
        started_ns = time.perf_counter_ns()
        response = self._exchange({"kind": "ping"})
        ended_ns = time.perf_counter_ns()
        if response.get("kind") != "pong":
            raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker did not answer ping")
        return {
            "duration_ns": ended_ns - started_ns,
            "kind": "empty_worker_ipc_diagnostic",
            "subtracted_from_samples": False,
        }

    def execute(
        self,
        relative_work_directory: str,
        timeout_seconds: int,
        operation: str = "capabilities",
        *,
        measure: bool | None = None,
        deadline_ns: int | None = None,
    ) -> JsonObject:
        # Establish the adopter's cleanup handler before cancellation can signal it.
        self.ping()
        timeout = timeout_seconds * 1000
        if deadline_ns is not None:
            timeout = min(timeout, (deadline_ns - time.perf_counter_ns()) // 1_000_000)
            if timeout < 1:
                raise BenchmarkError("BENCH_ADAPTIVE_WALL_LIMIT", "adaptive wall bound expired")
        return self._exchange(
            {
                "kind": "execute",
                "timeout_milliseconds": timeout,
                "work_directory": relative_work_directory,
                "operation": operation,
                "measure": self._measure if measure is None else measure,
                "engine_id": self._engine_id,
                "observe_utilization": self._observe_utilization,
                **(
                    {"stream_states": True}
                    if self._stream_states and operation in {"init", "train", "forward"}
                    else {}
                ),
                **(
                    {"launch_prefix": list(self._bound_launch_prefix)}
                    if self._bound_launch_prefix is not None
                    else {}
                ),
                **(
                    {"shell_identity": self._shell_identity}
                    if self._shell_identity is not None
                    else {}
                ),
            }
        )

    def disable_utilization_for_qualification(self) -> None:
        """Explicit private-protocol off control; this supplies no qualification by itself."""
        self._observe_utilization = False

    def enable_measurement_state_records(self) -> None:
        """Use bounded final-state drains for explicitly selected records-only diagnostics."""
        self._stream_states = True

    def engine_pids(self) -> set[int]:
        """Return live engine process-tree PIDs beneath this worker supervisor."""
        if self._process.poll() is not None:
            return set()
        return worker_engine_pids(self._process.pid)

    def close(self) -> None:
        try:
            if self._process.poll() is None:
                try:
                    self._exchange({"kind": "stop"})
                except BenchmarkError:
                    # Joining after a broken handshake must not hide an earlier worker crash.
                    # Only the exchange's actual timeout/cancellation path marks a forced stop.
                    stop_supervisor(self._process)
                self._process.wait(timeout=15)
        finally:
            # A cleanup refusal still owns these pipes; propagate it after close.
            for stream in (self._input, self._output, self._process.stderr):
                if stream is not None:
                    with suppress(OSError):
                        stream.close()
        if self._process.returncode != 0 and not (
            self._stopped_for_fault and self._process.returncode == 1
        ):
            raise BenchmarkError("BENCH_WORKER_EXIT", "worker supervisor did not complete cleanly")

    def __enter__(self) -> WorkerClient:
        return self

    def __exit__(self, *_exception: object) -> None:
        self.close()

    def _exchange(self, request: JsonObject) -> JsonObject:
        if self._process.poll() is not None:
            raise BenchmarkError(
                "BENCH_WORKER_EXIT", f"worker exited unexpectedly: {_worker_error(self._process)}"
            )
        _track_open_answer_wait(self, request)
        try:
            self._input.write(canonical_json_bytes(request) + b"\n")
            self._input.flush()
            serialized = read_response(
                self._process,
                _exchange_read_timeout(
                    request,
                    answer_wait_limit_ms=getattr(
                        self, "_session_answer_wait_ms", MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
                    ),
                ),
                lambda: (
                    request["kind"] in {"execute", "session"}
                    and (self._bundle_root / "cancel.json").exists()
                ),
            )
        except BenchmarkError:
            self._stopped_for_fault = True
            self._session_answer_wait_ms = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
            raise
        except (BrokenPipeError, OSError) as caught_error:
            self._session_answer_wait_ms = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
            raise BenchmarkError("BENCH_WORKER_IO", "worker exchange failed") from caught_error
        if (
            not serialized
            or len(serialized) > MAXIMUM_STREAM_BYTES
            or not serialized.endswith(b"\n")
        ):
            raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker response framing is invalid")
        response = parse_json_bytes(serialized[:-1], "worker response")
        if response.get("schema") != WORKER_RESPONSE_SCHEMA:
            raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker response schema differs")
        _reset_answer_wait_if_terminal(self, request, response)
        if "memory_observation" in response:
            if (
                request["kind"] != "execute"
                or not request.get("stream_states")
                or request["operation"] not in {"train", "forward"}
            ):
                raise BenchmarkError(
                    "BENCH_WORKER_PROTOCOL", "memory worker response scope differs"
                )
            publish_memory_response(
                self._bundle_root,
                require_string(request["work_directory"], "memory work directory"),
                response,
            )
        elif (
            request["kind"] == "execute"
            and request.get("stream_states")
            and request["operation"] in {"train", "forward"}
            and response.get("kind") != "error"
        ):
            raise BenchmarkError("BENCH_WORKER_PROTOCOL", "recorded execution omitted memory")
        if response.get("kind") == "error":
            raise BenchmarkError(
                require_string(response.get("code"), "worker error code"),
                require_string(response.get("message"), "worker error message"),
            )
        return response


def _answer_wait_limit_ms(
    request: JsonObject, default: int = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
) -> int:
    return require_integer(
        request.get("answer_wait_limit_milliseconds", default),
        1,
        MAXIMUM_ANSWER_WAIT_LIMIT_MS,
        "answer wait limit",
    )


def _track_open_answer_wait(client: WorkerClient, request: JsonObject) -> None:
    if request.get("kind") == "session" and request.get("command") == "open":
        client._session_answer_wait_ms = _answer_wait_limit_ms(request)


def _reset_answer_wait_if_terminal(
    client: WorkerClient, request: JsonObject, response: JsonObject
) -> None:
    if request.get("kind") == "session" and (
        request.get("command") in {"finish", "abort"}
        or response.get("kind") in {"session_terminal", "error"}
    ):
        client._session_answer_wait_ms = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS


def _base_exchange_read_timeout(request: JsonObject, timeout: int, max_timeout: int) -> float:
    kind = request.get("kind")
    command = request.get("command")
    if kind == "session" and command == "finish":
        if (
            request.get("allow_session_overrun") is True
            and request.get("slow_point_cleanup") is True
        ):
            return (timeout + max_timeout) / 1000 + 15
        return timeout / 1000 + 15
    if kind == "session" and command == "open":
        if "point_deadline_monotonic_ns" in request or "point_remaining_milliseconds" in request:
            # Worker enforces launch -> READY; controller bounds OPEN by remaining point time.
            return float("inf")
        return max(timeout, max_timeout) / 1000 + 15
    return timeout / 1000 + 15 if kind in {"execute", "session"} else 5


def _exchange_read_timeout(
    request: JsonObject,
    *,
    answer_wait_limit_ms: int = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS,
) -> float:
    raw_timeout = request.get("timeout_milliseconds", 0)
    if request.get("kind") == "session":
        command = str(request.get("command"))
        if command == "open":
            max_timeout = _answer_wait_limit_ms(request, answer_wait_limit_ms)
        elif command == "finish":
            max_timeout = require_integer(
                answer_wait_limit_ms, 1, MAXIMUM_ANSWER_WAIT_LIMIT_MS, "answer wait limit"
            )
        else:
            max_timeout = (
                maximum_session_timeout_seconds(
                    command,
                    work_count=request.get("work_count"),
                    allow_session_overrun=request.get("allow_session_overrun"),
                )
                * 1000
            )
    else:
        max_timeout = MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS
    timeout = require_integer(raw_timeout, 0, max_timeout, "timeout")
    read_timeout = _base_exchange_read_timeout(request, timeout, max_timeout)
    if "point_deadline_monotonic_ns" in request:
        point_deadline_ns = require_integer(
            request["point_deadline_monotonic_ns"],
            1,
            (1 << 63) - 1,
            "point deadline monotonic ns",
        )
        point_rem_s = max(0.0, point_deadline_ns / 1_000_000_000 - time.monotonic())
        read_timeout = min(read_timeout, point_rem_s + 15)
    if "point_remaining_milliseconds" in request:
        point_rem = require_integer(
            request["point_remaining_milliseconds"],
            1,
            MAXIMUM_POINT_REMAINING_MS,
            "point remaining timeout",
        )
        read_timeout = min(read_timeout, point_rem / 1000 + 15)
    return read_timeout


def _error_response(error: BenchmarkError) -> JsonObject:
    return {
        "code": error.code,
        "kind": "error",
        "message": str(error),
        "schema": WORKER_RESPONSE_SCHEMA,
    }


def _fail_active_session(active: ActiveSession, error: BenchmarkError) -> JsonObject:
    try:
        return active.fail(error)
    except BenchmarkError as cleanup_error:
        return _error_response(cleanup_error)


def _worker_admitted(executable_fd: int, expected_sha256: str, bundle_fd: int) -> bool:
    _set_prctl(_LINUX_PR_SET_CHILD_SUBREAPER, 1)
    if os.getppid() == 1 or not verify_executable_descriptor(executable_fd, expected_sha256):
        return False
    try:
        return stat.S_ISDIR(os.fstat(bundle_fd).st_mode)
    except OSError:
        return False


def serve(
    executable_fd: int,
    expected_sha256: str,
    bundle_fd: int,
    authority: tuple[int, ...] = (),
) -> int:
    # The same subreaper/lock owner survives controller death to join its tree.
    if not _worker_admitted(executable_fd, expected_sha256, bundle_fd):
        return 2
    try:
        record_armed_descendant(authority, os.getpid())
    except BenchmarkError:
        return 2
    active: ActiveSession | None = None
    with adopt_authority_descriptors(authority):
        try:
            for line in sys.stdin.buffer:
                stop = False
                try:
                    request = parse_json_bytes(line.removesuffix(b"\\n"), "worker request")
                    response, active, stop = _worker_request(
                        executable_fd, bundle_fd, expected_sha256, request, active
                    )
                except BenchmarkError as error:
                    if active is not None:
                        response, active = _fail_active_session(active, error), None
                    else:
                        response = _error_response(error)
                _write_response(response)
                if stop:
                    return 0
        finally:
            if active is not None:
                active.close()
    return 0


def _worker_request(
    executable_fd: int,
    bundle_fd: int,
    expected_sha256: str,
    request: JsonObject,
    active: ActiveSession | None,
) -> tuple[JsonObject, ActiveSession | None, bool]:
    kind = require_string(request.get("kind"), "worker request kind")
    if active is not None and kind not in {"ping", "session", "stop"}:
        raise BenchmarkError("BENCH_SESSION_ORDER", "ordinary session owns this worker")
    if kind == "ping":
        require_exact_fields(request, frozenset({"kind"}), "ping request")
        return {"kind": "pong", "schema": WORKER_RESPONSE_SCHEMA}, active, False
    if kind == "execute":
        return _execute(executable_fd, bundle_fd, request, expected_sha256), active, False
    if kind == "session":
        response, active = _session_request(
            executable_fd, bundle_fd, expected_sha256, request, active
        )
        return response, active, False
    if kind == "stop":
        require_exact_fields(request, frozenset({"kind"}), "stop request")
        if active is not None:
            active.close()
        return {"kind": "stopped", "schema": WORKER_RESPONSE_SCHEMA}, None, True
    raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker request kind is unknown")


def _session_request(
    executable_fd: int,
    bundle_fd: int,
    expected_sha256: str,
    request: JsonObject,
    active: ActiveSession | None,
) -> tuple[JsonObject, ActiveSession | None]:
    if request.get("command") != "open":
        if active is None:
            raise BenchmarkError("BENCH_SESSION_ORDER", "no live ordinary session")
        response = _session_exchange(active, request)
        return response, None if active.state.finished else active
    if active is not None:
        raise BenchmarkError("BENCH_SESSION_ORDER", "ordinary session already open")
    active = _start_ordinary_session(executable_fd, bundle_fd, request, expected_sha256)
    try:
        timeout = require_integer(
            request["timeout_milliseconds"],
            1,
            _answer_wait_limit_ms(request),
            "session timeout",
        )
        return active.start(timeout / 1000), active
    except BenchmarkError as error:
        return _fail_active_session(active, error), None


def _bool_session_controls(request: JsonObject, fields: tuple[str, ...]) -> set[str]:
    present: set[str] = set()
    for field in fields:
        if field in request:
            if type(request[field]) is not bool:
                raise BenchmarkError("BENCH_SESSION_ORDER", f"{field} control must be boolean")
            present.add(field)
    return present


def _session_exchange(active: ActiveSession, request: JsonObject) -> JsonObject:
    command = request.get("command")
    optional = set()
    if command == "run":
        optional |= {"work_count"} | _bool_session_controls(
            request, ("observe_steady_memory", "observe_gpu_memory", "allow_session_overrun")
        )
        if (
            request.get("observe_gpu_memory") is True
            and request.get("observe_steady_memory") is not True
        ):
            raise BenchmarkError(
                "BENCH_SESSION_ORDER", "observe_gpu_memory requires observe_steady_memory"
            )
    elif command == "finish":
        optional |= _bool_session_controls(request, ("allow_session_overrun", "slow_point_cleanup"))
        if (
            request.get("slow_point_cleanup") is True
            and request.get("allow_session_overrun") is not True
        ):
            raise BenchmarkError(
                "BENCH_SESSION_ORDER", "slow_point_cleanup requires allow_session_overrun"
            )
    if command != "abort" and "point_remaining_milliseconds" in request:
        require_integer(
            request["point_remaining_milliseconds"],
            1,
            MAXIMUM_POINT_REMAINING_MS,
            "point remaining timeout",
        )
        optional.add("point_remaining_milliseconds")
    if command != "abort" and "point_deadline_monotonic_ns" in request:
        require_integer(
            request["point_deadline_monotonic_ns"],
            1,
            (1 << 63) - 1,
            "point deadline monotonic ns",
        )
        optional.add("point_deadline_monotonic_ns")
    require_exact_fields(
        request,
        frozenset({"kind", "command", "timeout_milliseconds"} | optional),
        "ordinary session command",
    )
    if command == "abort":
        raise BenchmarkError("BENCH_CANCELLED", "ordinary session abandoned before FINISH")
    return active.exchange(request)


def _ordinary_session_launch(
    request: JsonObject,
) -> tuple[EngineInvocation, tuple[str, ...] | None]:
    fields = {
        "kind",
        "command",
        "work_directory",
        "operation",
        "timeout_milliseconds",
        "session_work_limit",
        "session_id",
        "source_binding",
        "source_binding_reference",
        "engine_id",
        "observe_utilization",
        "stream_states",
    }
    optional = {
        name
        for name in (
            "launch_prefix",
            "shell_identity",
            "finish_rule",
            "session_timeout_milliseconds",
            "answer_wait_limit_milliseconds",
            "point_remaining_milliseconds",
            "point_deadline_monotonic_ns",
        )
        if name in request
    }
    require_exact_fields(request, frozenset(fields | optional), "ordinary session OPEN control")
    if "finish_rule" in request and request["finish_rule"] != "positive_prefix":
        raise BenchmarkError("BENCH_SESSION_OPEN", "unknown ordinary session finish rule")
    if "session_timeout_milliseconds" in request:
        require_integer(
            request["session_timeout_milliseconds"],
            1,
            MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS,
            "post-READY session timeout",
        )
    if "point_remaining_milliseconds" in request:
        require_integer(
            request["point_remaining_milliseconds"],
            1,
            MAXIMUM_POINT_REMAINING_MS,
            "point remaining timeout",
        )
    if "point_deadline_monotonic_ns" in request:
        require_integer(
            request["point_deadline_monotonic_ns"],
            1,
            (1 << 63) - 1,
            "point deadline monotonic ns",
        )
    operation = require_string(request["operation"], "ordinary session operation")
    if operation not in {"train", "forward"} or request["command"] != "open":
        raise BenchmarkError("BENCH_SESSION_OPERATION", "only ordinary train/forward OPEN")
    answer_wait_ms = _answer_wait_limit_ms(request)
    timeout = require_integer(request["timeout_milliseconds"], 1, answer_wait_ms, "session timeout")
    prefix = launch_prefix(request["launch_prefix"]) if "launch_prefix" in request else None
    executable = (
        prefix[0]
        if prefix
        else dotnet_adapter(require_string(request["engine_id"], "engine id")).executable_name
    )
    if (
        type(request["observe_utilization"]) is not bool
        or type(request["stream_states"]) is not bool
    ):
        raise BenchmarkError("BENCH_SESSION_OPEN", "observation controls must be boolean")
    return EngineInvocation(operation, executable, timeout), prefix


def _post_ready_timeout_seconds(request: JsonObject) -> float | None:
    if "session_timeout_milliseconds" not in request:
        return None
    return (
        require_integer(
            request["session_timeout_milliseconds"],
            1,
            MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS,
            "post-READY session timeout",
        )
        / 1000
    )


def _prepare_session_state(
    work_fd: int, request: JsonObject, operation: str, cleanup: ExitStack
) -> tuple[CompletionReadPlan, SessionState, dict[str, str], JsonObject]:
    plan = prepare_completion(work_fd, stream_states=cast(bool, request["stream_states"]))
    cleanup.callback(plan.close)
    state = SessionState.for_request(
        plan.request.payload,
        require_string(request["session_id"], "session nonce"),
        require_object(request["source_binding"], "existing source binding"),
        require_integer(request["session_work_limit"], 1, (1 << 53) - 1, "session work"),
        positive_prefix="finish_rule" in request,
    )
    ordinary = parse_json_bytes(plan.request.payload, "ordinary OPEN")
    if ordinary["verb"] != operation:
        raise BenchmarkError("BENCH_SESSION_OPERATION", "launch/request ordinary verbs differ")
    require_session_request_work(work_fd, ordinary, state.work_limit, maximum=state.forward_maximum)
    base_environment = session_environment(work_fd, request, state.source_binding)
    child_environment, compile_cache_isolation = prepare_isolated_compile_cache(
        state.session_id, base_environment, cleanup
    )
    return plan, state, child_environment, compile_cache_isolation


def _resolve_open_point_deadline(request: JsonObject, entry_monotonic: float) -> float | None:
    deadline: float | None = None
    if "point_deadline_monotonic_ns" in request:
        deadline_ns = require_integer(
            request["point_deadline_monotonic_ns"],
            1,
            (1 << 63) - 1,
            "point deadline monotonic ns",
        )
        deadline = deadline_ns / 1_000_000_000
    if "point_remaining_milliseconds" in request:
        rem_ms = require_integer(
            request["point_remaining_milliseconds"],
            1,
            MAXIMUM_POINT_REMAINING_MS,
            "point remaining timeout",
        )
        rel_deadline = entry_monotonic + rem_ms / 1000
        deadline = rel_deadline if deadline is None else min(deadline, rel_deadline)
    return deadline


def _require_point_time_remaining(point_deadline: float | None, now: float | None = None) -> None:
    if point_deadline is not None and (time.monotonic() if now is None else now) >= point_deadline:
        raise BenchmarkError("BENCH_POINT_WALL_LIMIT", "point wall-time limit reached")


def _start_ordinary_session(
    executable_fd: int, bundle_fd: int, request: JsonObject, expected_sha256: str
) -> ActiveSession:
    entry_monotonic = time.monotonic()
    preparation_started_ns = time.perf_counter_ns()
    invocation, prefix = _ordinary_session_launch(request)
    point_deadline = _resolve_open_point_deadline(request, entry_monotonic)
    _require_point_time_remaining(point_deadline, entry_monotonic)
    operation, _executable, timeout = invocation
    cleanup = ExitStack()
    process = None
    try:
        relative = _relative_work_directory(
            require_string(request["work_directory"], "work directory")
        )
        work_fd = _open_relative_directory(bundle_fd, relative)
        cleanup.callback(os.close, work_fd)
        plan, state, child_environment, compile_cache_isolation = _prepare_session_state(
            work_fd, request, operation, cleanup
        )
        shell = cleanup.enter_context(
            authenticated_shell_launch(
                executable_fd,
                expected_sha256,
                require_object(request["shell_identity"], "shell")
                if "shell_identity" in request
                else None,
            )
        )
        _require_point_time_remaining(point_deadline)
        gpu_exclusive = has_exclusive_gpu_lease()
        sampler = UtilizationSampler(
            enabled=cast(bool, request["observe_utilization"]), observe_gpu=gpu_exclusive
        )
        memory = MemorySampler(observe_graphics=gpu_exclusive)
        _require_point_time_remaining(point_deadline)
        process, status, launch_started_ns = _start_engine_process(
            executable_fd,
            work_fd,
            invocation,
            LaunchObservation(sampler, prefix, shell, memory),
            session=child_environment,
        )
        if status is not None:
            cleanup.callback(status.close)
        completion_owner = SessionCompletionOwner(work_fd, request, sampler, memory, state)
        loading_origin = (
            launch_started_ns / 1_000_000_000 if launch_started_ns is not None else time.monotonic()
        )
        return ActiveSession(
            SessionResources(
                work_fd,
                bundle_fd,
                process,
                plan,
                sampler,
                memory,
                status,
                cleanup,
                prefix is not None,
                partial(_session_completion, completion_owner),
                preparation_started_ns,
                launch_started_ns,
                _post_ready_timeout_seconds(request),
                _answer_wait_limit_ms(request),
                compile_cache_isolation,
            ),
            state,
            loading_origin + timeout / 1000,
            point_deadline=point_deadline,
        )
    except BaseException:
        if process is not None:
            terminate_descendants(process, {process.pid}, terminate=True)
        cleanup.close()
        raise


def _session_completion(
    owner: SessionCompletionOwner,
    completed: CompletedBytes,
    stderr: bytes,
    cleanup: str,
) -> JsonObject:
    work_fd, request, sampler, memory, state = owner
    proof = TrainedWeightsProof.for_finished_session(
        require_string(request["engine_id"], "selected engine"),
        require_string(request["operation"], "selected operation"),
        state,
    )
    return _finished_execution(
        work_fd,
        {**request, "measure": False},
        InvocationCompletion(
            CapturedStreams(b"", stderr),
            ProcessTerminal("completed", cleanup, 0),
            completed,
            None,
            sampler.finish(),
            memory.finish() if request["stream_states"] else None,
            None,
            sampler.child_affinity.record(),
        ),
        proof=proof,
    )


# source-exception: rules=SOURCE_FUNCTION_SIZE; reason=Inclusive clock window; owner=Python harness
def _execute(
    executable_fd: int, bundle_fd: int, request: JsonObject, expected_sha256: str | None = None
) -> JsonObject:
    require_exact_fields(
        request,
        frozenset(
            {
                "kind",
                "timeout_milliseconds",
                "work_directory",
                "operation",
                "measure",
                "engine_id",
                "observe_utilization",
            }
        )
        | ({"launch_prefix"} if "launch_prefix" in request else set())
        | ({"shell_identity"} if "shell_identity" in request else set())
        | ({"stream_states"} if "stream_states" in request else set()),
        "execute request",
    )
    relative = _relative_work_directory(require_string(request["work_directory"], "work directory"))
    timeout_ms = require_integer(
        request["timeout_milliseconds"], 1, MAXIMUM_STANDARD_COMMAND_TIMEOUT_MS, "timeout"
    )
    operation = require_string(request["operation"], "operation")
    prefix = (
        launch_prefix(request["launch_prefix"], registered_build=operation == "registered_build")
        if "launch_prefix" in request
        else None
    )
    executable_name = (
        prefix[0]
        if prefix is not None
        else dotnet_adapter(require_string(request["engine_id"], "engine id")).executable_name
    )
    if operation not in {"capabilities", "init", "train", "forward", "registered_build"}:
        raise BenchmarkError("BENCH_WORKER_PROTOCOL", "worker operation is not admitted")
    stream_states = _streaming_request(request, operation)
    if (
        operation == "registered_build" and (prefix is None or request["measure"] is not False)
    ) or (operation == "forward" and prefix is None):
        raise BenchmarkError(
            "BENCH_WORKER_PROTOCOL", "registered build requires an untimed bound argv"
        )
    if not isinstance(request["measure"], bool):
        raise BenchmarkError("BENCH_WORKER_PROTOCOL", "measure must be boolean")
    if not isinstance(request["observe_utilization"], bool):
        raise BenchmarkError("BENCH_WORKER_PROTOCOL", "observe_utilization must be boolean")
    work_fd = _open_relative_directory(bundle_fd, relative)
    try:
        plan = (
            (
                prepare_completion(work_fd, stream_states=True)
                if stream_states
                else prepare_completion(work_fd)
            )
            if operation in {"init", "train", "forward"}
            else None
        )
        completed = None
        try:
            with authenticated_shell_launch(
                executable_fd,
                expected_sha256,
                require_object(request["shell_identity"], "bound shell")
                if "shell_identity" in request
                else None,
            ) as shell:
                gpu_exclusive = has_exclusive_gpu_lease()
                sampler = UtilizationSampler(
                    enabled=request["observe_utilization"], observe_gpu=gpu_exclusive
                )
                memory = (
                    MemorySampler(observe_graphics=gpu_exclusive)
                    if stream_states and operation in {"train", "forward"}
                    else None
                )
                started_ns = time.perf_counter_ns()
                stdout, stderr, outcome, cleanup, exit_code = _run_engine(
                    executable_fd,
                    bundle_fd,
                    work_fd,
                    EngineInvocation(
                        operation=operation,
                        executable_name=executable_name,
                        timeout_milliseconds=timeout_ms,
                    ),
                    LaunchObservation(
                        sampler=sampler, prefix=prefix, shell_launch=shell, memory=memory
                    ),
                )
                completion_error: BenchmarkError | None = None
                try:
                    completed = (
                        plan.consume()
                        if plan is not None and outcome == "completed" and exit_code == 0
                        else None
                    )
                except BenchmarkError as error:
                    completion_error = error
                finally:
                    completed_ns = time.perf_counter_ns()
                    duration_ns = completed_ns - started_ns if request["measure"] else None
                utilization = sampler.finish()
                memory_observation = memory.finish() if memory is not None else None
                return _finished_execution(
                    work_fd,
                    request,
                    InvocationCompletion(
                        CapturedStreams(stdout, stderr),
                        ProcessTerminal(outcome, cleanup, exit_code),
                        completed,
                        duration_ns,
                        utilization,
                        memory_observation,
                        completion_error,
                        sampler.child_affinity.record(),
                        observe_wall(started_ns, completed_ns, ORDINARY_BASIS),
                    ),
                )
        finally:
            if completed is not None:
                completed.close()
            if plan is not None:
                plan.close()
    finally:
        os.close(work_fd)


def _retain_supervision_failure(work_fd: int, completion: InvocationCompletion) -> None:
    stdout, stderr = completion.streams
    outcome, cleanup, exit_code = completion.terminal
    if cleanup != CLEANUP_FAILED_STATUS and outcome != "overflow":
        return
    # Retain bounded captured prefixes, never treat an overflow as a complete stream.
    for name, payload in (("stdout", stdout), ("stderr", stderr)):
        write_new_at(work_fd, "failure-" + name + ".bin", payload)
    write_new_at(
        work_fd,
        "worker-failure.json",
        canonical_json_bytes(
            {
                "status": "failed",
                "outcome": outcome,
                "descendant_cleanup_status": cleanup,
                "exit_code": exit_code,
                "duration_ns": completion.duration_ns,
                "streams_complete": outcome != "overflow",
                "stdout": {
                    "path": "failure-stdout.bin",
                    "byte_count": len(stdout),
                    "sha256": sha256_bytes(stdout),
                },
                "stderr": {
                    "path": "failure-stderr.bin",
                    "byte_count": len(stderr),
                    "sha256": sha256_bytes(stderr),
                },
                "utilization": completion.utilization,
                "publication_eligible": False,
            }
        ),
    )


def _finished_execution(
    work_fd: int,
    request: JsonObject,
    completion: InvocationCompletion,
    *,
    proof: TrainedWeightsProof | None = None,
) -> JsonObject:
    # All serialization, hashes/schema/joins/input checks follow the STOP clock.
    try:
        _retain_supervision_failure(work_fd, completion)
        if completion.error is not None:
            raise completion.error
        if completion.completed is not None:
            consume_completion(
                Path(f"/proc/self/fd/{work_fd}"),
                completion.completed,
                generic="launch_prefix" in request,
                proof=proof,
            )
        result = _execution_response(work_fd, request, completion)
    except BenchmarkError as error:
        if completion.memory is None:
            raise
        result = {
            "kind": "error",
            "status": "failed",
            "code": error.code,
            "message": str(error),
            "duration_ns": completion.duration_ns,
            "timing_scope": measured_timing_scope(require_string(request["operation"], "operation"))
            if request["measure"]
            else "untimed_functional_protocol_smoke",
            "descendant_cleanup_status": completion.terminal.cleanup,
            "exit_code": completion.terminal.exit_code,
        }
    return {
        **result,
        "schema": WORKER_RESPONSE_SCHEMA,
        "utilization": completion.utilization,
        "child_affinity_observation": completion.child_affinity,
        "wall_observation": completion.wall,
        **({"memory_observation": completion.memory} if completion.memory is not None else {}),
    }


def _streaming_request(request: JsonObject, operation: str) -> bool:
    value = request.get("stream_states", False)
    if not isinstance(value, bool) or (value and operation not in {"init", "train", "forward"}):
        raise BenchmarkError(
            "BENCH_WORKER_PROTOCOL", "state streaming is limited to ordinary state/graph work"
        )
    return value


def _execution_response(
    work_fd: int, request: JsonObject, completion: InvocationCompletion
) -> JsonObject:
    operation = require_string(request["operation"], "operation")
    stdout, stderr = completion.streams
    outcome, cleanup, exit_code = completion.terminal
    duration_ns = completion.duration_ns
    completed = completion.completed
    if cleanup == CLEANUP_FAILED_STATUS:
        raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", "engine descendants survived cleanup")
    status = (
        "cancelled"
        if outcome == "cancelled"
        else "timed_out"
        if outcome == "timed_out"
        else "failed"
        if outcome == "overflow" or exit_code != 0 or cleanup.endswith("terminated")
        else "succeeded"
    )
    if outcome == "overflow":
        raise BenchmarkError("BENCH_ENGINE_OUTPUT", "engine diagnostic stream exceeds bound")
    return {
        "completion_files": cast(list[JsonValue], completed.records())
        if completed is not None
        else [],
        "descendant_cleanup_status": cleanup,
        "duration_ns": duration_ns,
        "exit_code": exit_code,
        "kind": "execution",
        "schema": WORKER_RESPONSE_SCHEMA,
        "status": status,
        "stderr": write_stream_record(work_fd, stderr),
        "stdout": write_stream_record(work_fd, stdout),
        "timing_scope": measured_timing_scope(operation)
        if request["measure"]
        else "untimed_functional_protocol_smoke",
    }


def _open_relative_directory(root_fd: int, relative: PurePosixPath) -> int:
    current = os.dup(root_fd)
    try:
        for part in relative.parts:
            replacement = os.open(
                part,
                _DIRECTORY_OPEN_FLAGS,
                dir_fd=current,
            )
            os.close(current)
            current = replacement
        return current
    except OSError as caught_error:
        os.close(current)
        raise BenchmarkError(
            "BENCH_WORK_DIRECTORY", "worker directory is unavailable"
        ) from caught_error


def _write_response(response: JsonObject) -> None:
    sys.stdout.buffer.write(canonical_json_bytes(response) + b"\n")
    sys.stdout.buffer.flush()


def _set_prctl(option: int, value: int | signal.Signals) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(option, value) != 0:
        os._exit(127)


def _worker_error(process: subprocess.Popen[bytes]) -> str:
    if process.stderr is None:
        return "no stderr"
    try:
        serialized = process.stderr.read(MAXIMUM_STREAM_BYTES)
        return serialized.decode("utf-8", errors="replace")[-2000:]
    except OSError:
        return "stderr unavailable"


def _relative_work_directory(value: str) -> PurePosixPath:
    return PurePosixPath(validate_relative_path(value, "worker directory"))


def launch_prefix(value: JsonValue, *, registered_build: bool = False) -> tuple[str, ...]:
    try:
        return validated_launch_prefix(value, registered_build=registered_build)
    except ValueError as error:
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", str(error)) from error


def _start_engine_process(
    executable_fd: int,
    work_fd: int,
    invocation: EngineInvocation,
    observation: LaunchObservation,
    *,
    session: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[bytes], GuardExecStatus | None, int | None]:
    operation, executable_name, _timeout_ms = invocation
    _sampler, prefix, shell, _memory = observation
    if shell is not None and (prefix is None or len(prefix) != 1):
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "POSIX launcher requires its exact path prefix")
    try:
        exec_status = GuardExecStatus()
    except OSError as error:
        raise BenchmarkError(
            "BENCH_ENGINE_LAUNCH", "exec observation pipe could not start"
        ) from error
    argv = [
        sys.executable,
        # This guard is stdlib-only. Its absolute file path survives cwd changes
        # without changing the engine's authenticated closed environment.
        os.fspath(Path(__file__).resolve().with_name("worker_guard.py")),
        *(["--exec-status-fd", str(exec_status.write_fd)] if exec_status is not None else []),
        *(["--ordinary-session"] if session is not None else []),
        str(executable_fd),
        operation,
        executable_name,
    ]
    if prefix is not None:
        argv.append(json.dumps(list(prefix), separators=(",", ":")))
    if shell is not None:
        argv.append(json.dumps(list(shell), separators=(",", ":")))
    try:
        launch_started_ns = time.perf_counter_ns() if session is not None else None
        process = subprocess.Popen(
            argv,
            cwd=f"/proc/self/fd/{work_fd}",
            stdin=subprocess.PIPE if session is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            pass_fds=(
                executable_fd,
                work_fd,
                *((exec_status.write_fd,) if exec_status is not None else ()),
                *(shell or ()),
            ),
            start_new_session=True,
            env=session,
        )
    except OSError as error:
        if exec_status is not None:
            exec_status.close()
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "bound engine could not start") from error
    try:
        record_armed_descendant(inherited_authority_descriptors(), process.pid)
    except BenchmarkError:
        terminate_descendants(process, {process.pid}, terminate=True)
        if exec_status is not None:
            exec_status.close()
        raise
    if exec_status is not None:
        exec_status.spawned()
        _sampler.child_affinity.watch(process.pid, exec_status.started)
    return process, exec_status, launch_started_ns


def _run_engine(
    executable_fd: int,
    bundle_fd: int,
    work_fd: int,
    invocation: EngineInvocation,
    observation: LaunchObservation,
) -> tuple[bytes, bytes, str, str, int | None]:
    process, exec_status, _launch_started_ns = _start_engine_process(
        executable_fd, work_fd, invocation, observation
    )
    sampler, _prefix, _shell, memory = observation
    timeout_ms = invocation.timeout_milliseconds
    with process:
        controller = os.getppid()
        outcome, tracked = "failed", {process.pid}

        def reaped(pid: int, usage: resource.struct_rusage) -> None:
            if pid == process.pid:
                sampler.owned_root_reaped()
            if memory is not None and pid == process.pid:
                floor = exec_status.floor_kb() if exec_status is not None else None
                memory.reaped(pid, usage, preexec_floor_kb=floor)

        try:
            stdout, stderr, outcome, tracked = drain_bounded(
                process,
                timeout_ms / 1000,
                lambda: (
                    os.getppid() != controller
                    or controller == 1
                    or Path(f"/proc/self/fd/{bundle_fd}/cancel.json").exists()
                ),
                sampler.poll,
                ProcessObservations(
                    lambda owned: (
                        memory.poll(owned)
                        if memory is not None and exec_status is not None and exec_status.started()
                        else None
                    ),
                    reaped,
                ),
            )
        finally:
            try:
                cleanup = terminate_descendants(
                    process, tracked, terminate=outcome != "completed", observe_reaped=reaped
                )
                if memory is not None:
                    # Device counters only; dead roots are not failed RSS reads.
                    memory.poll(set(), force=True)
            finally:
                if exec_status is not None:
                    exec_status.close()
        if process.returncode is not None:
            sampler.owned_root_reaped()
    return stdout, stderr, outcome, cleanup, process.returncode


if __name__ == "__main__":
    if (
        len(sys.argv) in {_SERVE_ARGUMENT_COUNT, _SERVE_AUTHORITY_ARGUMENT_COUNT}
        and sys.argv[1] == "--serve"
    ):
        inherited = (
            tuple(int(fd) for fd in sys.argv[5].split(",") if fd)
            if len(sys.argv) == _SERVE_AUTHORITY_ARGUMENT_COUNT
            else ()
        )
        raise SystemExit(serve(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), inherited))
    raise SystemExit(2)
