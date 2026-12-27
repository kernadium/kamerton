"""Bound existing executor children without changing their argv, environment or affinity."""

from __future__ import annotations

import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import dataclass, replace
from io import FileIO
from pathlib import Path
from threading import Event, Timer
from typing import BinaryIO

from kamerton_build import configure_reuse, pinned_cpu

from . import command_supervisor, integrated_gpu_authority, lane_locks, machine_concurrency
from .execution_cancellation import (
    CANCELLED_EXIT,
    CommandCancelledError,
    RunCancellation,
    active_cancellations,
    current_cancellation,
)
from .execution_cancellation import (
    SUPERVISION_LOCK as _SUPERVISED_LOCK,
)

__all__ = [
    "TIME_LIMIT_EXIT",
    "StreamRoute",
    "end_supervised_commands",
    "fresh_log_directory",
    "run_forwarded",
]

# Derived: the guarded full run's per-stream bound (16 MiB). A command printing more
# already fails that run, so past it only the forwarded stream continues and the outer bound
# stops a runaway child as before; a larger value would only add disk use.
_COMMAND_LOG_BYTES = 16 << 20
_TRUNCATION_NOTE = b"\n[command log bound reached; the forwarded build stream has the rest]\n"
# Cleanup listing for build/quality/command-logs, which gets one folder per invocation (policy,
# not numerics). The newest twenty are never listed, enough for a day of development checks; an
# older folder is listed once nothing was added to it for a week, far longer than any build run.
# Listing only: the run-folder cleanup removes folders once their change has landed.
_KEPT_LOG_FOLDERS = 20
_LOG_FOLDER_IDLE_SECONDS = 7 * 24 * 60 * 60
# Derived: the longest standard-error line kept whole (64 KiB + 1 byte); a longer
# unterminated stretch is forwarded as it is, so memory stays bounded.
_ERROR_LINE_BYTES = 65537
# The exit status of a command ended for exceeding its time limit (the timeout(1) convention).
TIME_LIMIT_EXIT = command_supervisor.TIME_LIMIT_EXIT
# How long a supervisor gets, past the command's limit, to end the command's processes itself.
_SUPERVISOR_GRACE_SECONDS = 30.0
_CANCEL_POLL_SECONDS = 0.1
_BACKSTOP_SCANS = 20
_BACKSTOP_SCAN_PAUSE_SECONDS = 0.05


def _write_all(descriptor: int, data: bytes) -> None:
    pending = memoryview(data)
    while pending:
        pending = pending[os.write(descriptor, pending) :]


def _refuse_before_launch(reason: str, log_stem: Path | None) -> int:
    """Never start a command whose pinned kernels would stop it with an illegal instruction."""
    message = f"refused before launch: {reason}\n".encode()
    _write_all(sys.stderr.fileno(), message)
    if log_stem is not None:
        log_stem.with_name(f"{log_stem.name}.stderr.log").write_bytes(message)
    return 2


@dataclass(slots=True)
class _CommandLog:
    """One command's own bounded copy of one forwarded stream; it never stops the command."""

    file: FileIO
    remaining: int
    stopped: str = ""

    def copy(self, chunk: bytes) -> None:
        if self.stopped:
            return
        kept = chunk[: self.remaining]
        try:
            _write_all(self.file.fileno(), kept)
            self.remaining -= len(kept)
            if len(kept) < len(chunk):
                self.stopped = "bound reached"
                _write_all(self.file.fileno(), _TRUNCATION_NOTE)
        except OSError as error:
            # A full disk loses only the copy; the forwarded stream already has the bytes.
            self.stopped = f"{type(error).__name__}: {error}"


def _open_log(path: Path) -> FileIO:
    """Create one log file; exclusive creation, so an older attempt's log is never reused."""
    return path.open("xb", buffering=0)


@contextmanager
def _command_logs(
    log_stem: Path | None, streams: Sequence[str]
) -> Iterator[dict[str, _CommandLog]]:
    """Open fresh per-stream logs before launch; after the command, name any incomplete log."""
    logs: dict[str, _CommandLog] = {}
    with ExitStack() as files:
        if log_stem is not None:
            for stream in streams:
                path = log_stem.with_name(f"{log_stem.name}.{stream}.log")
                logs[stream] = _CommandLog(files.enter_context(_open_log(path)), _COMMAND_LOG_BYTES)
        yield logs
    for stream, log in logs.items():
        if log.stopped and log.stopped != "bound reached":
            note = f"command log {log_stem}.{stream}.log is incomplete: {log.stopped}\n"
            _write_all(sys.stderr.fileno(), note.encode())


@dataclass(frozen=True, slots=True)
class StreamRoute:
    """Optional changes to forwarding: standard output into a file, retained error lines, a time
    limit, inherited descriptors and explicit child supervision."""

    stdout_target: BinaryIO | None = None
    retain_stderr_line: Callable[[bytes], bool] | None = None
    # A command given a limit, supervision, or cancellation runs under command_supervisor: when
    # the command ends, when the limit passes, when fail-fast cancels the run, or when the front
    # door is interrupted, every process the command started is ended before this call returns,
    # and a command over its limit reports TIME_LIMIT_EXIT. Descriptors listed here are inherited
    # by the command (a held lock).
    time_limit_seconds: float | None = None
    inherited_descriptors: tuple[int, ...] = ()
    supervised: bool = False


class _ErrorLines:
    """Split standard error into lines so a route can retain some instead of forwarding them."""

    def __init__(self, retain: Callable[[bytes], bool]) -> None:
        self.retain = retain
        self.pending = b""

    def forwardable(self, chunk: bytes) -> bytes:
        *complete, self.pending = (self.pending + chunk).split(b"\n")
        lines = [line + b"\n" for line in complete]
        # End of stream (an empty chunk) or an overlong stretch releases the partial line.
        if self.pending and (not chunk or len(self.pending) > _ERROR_LINE_BYTES):
            lines.append(self.pending)
            self.pending = b""
        forwardable = bytearray()
        for line in lines:
            # retain() may keep the line for its route, so it runs once per line, in order.
            if not self.retain(line):
                forwardable += line
        return bytes(forwardable)


def _prepared_launch(
    argv: Sequence[str], env: Mapping[str, str], route: StreamRoute, cwd: Path
) -> tuple[Sequence[str], Mapping[str, str], StreamRoute]:
    """Apply the GPU authority and the thread limit of the present context to one launch.

    A fresh C++ configure gets no thread limit: it compiles only small probes, and its recorded
    environment must not change with the number of commands that run side by side."""
    argv, env, route = integrated_gpu_authority.apply_to_launch(argv, env, route, cwd=cwd)
    thread_limit = machine_concurrency.active_thread_limit()
    if thread_limit is not None and configure_reuse.configure_roots(cwd, argv) is None:
        env = machine_concurrency.apply_thread_bounds(argv, env, thread_limit)
    return argv, env, route


def launch_environment(
    argv: Sequence[str], env: Mapping[str, str], *, cwd: Path
) -> Mapping[str, str]:
    """The environment that run_forwarded gives to this command in the present context."""
    return _prepared_launch(argv, env, StreamRoute(), cwd)[1]


def run_forwarded(
    argv: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log_stem: Path | None = None,
    route: StreamRoute | None = None,
) -> int:
    """Isolate child writer flags and forward bounded chunks without collecting output.

    A child may set O_NONBLOCK on its stdout/stderr open-file descriptions.
    Private pipes prevent that change from reaching the executor or concurrent siblings.
    Existing outer supervision still owns stream limits, deadlines and descendants.
    With a log stem, each forwarded stream is also copied to its own fresh bounded file, so
    one command's output stays readable on its own while side-by-side siblings share the
    forwarded streams. A command pinning OpenBLAS kernels this CPU cannot run never starts.
    """
    argv, env, resolved_route = _prepared_launch(argv, env, route or StreamRoute(), cwd)
    lane_fds = lane_locks.active_lane_descriptors()
    if lane_fds:
        merged_fds = tuple(dict.fromkeys((*resolved_route.inherited_descriptors, *lane_fds)))
        resolved_route = replace(resolved_route, inherited_descriptors=merged_fds, supervised=True)
    refusal = pinned_cpu.command_refusal(argv, env)
    if refusal is not None:
        return _refuse_before_launch(refusal, log_stem)
    return _forward(argv, cwd, env, log_stem, resolved_route)


_SUPERVISED: set[subprocess.Popen[bytes]] = set()


def end_supervised_commands() -> None:
    """Trigger active cancellations and tell every running supervisor to end its process tree."""
    with _SUPERVISED_LOCK:
        cancellations = active_cancellations()
        running = tuple(_SUPERVISED)
    for cancel in cancellations:
        cancel.trigger()
    for supervisor in running:
        with suppress(ProcessLookupError):
            supervisor.send_signal(signal.SIGTERM)


def _kill_supervised(supervisor: subprocess.Popen[bytes]) -> None:
    """Last resort: end the command and what it started, then the supervisor itself."""
    command_supervisor.kill_supervised(
        supervisor, scans=_BACKSTOP_SCANS, pause_seconds=_BACKSTOP_SCAN_PAUSE_SECONDS
    )


@contextmanager
def _backstop(child: subprocess.Popen[bytes], seconds: float | None) -> Iterator[Event]:
    """Last resort: end the supervisor's whole process group if it has not ended in time."""
    expired = Event()

    def end_group() -> None:
        expired.set()
        _kill_supervised(child)

    timer = None if seconds is None else Timer(seconds, end_group)
    if timer is not None:
        timer.start()
    try:
        yield expired
    finally:
        if timer is not None:
            timer.cancel()


def _launch_argv(
    argv: Sequence[str], route: StreamRoute, *, supervised: bool | None = None
) -> list[str]:
    """The command itself, or the command under its supervisor when bounded or cancellable."""
    use_supervisor = (
        (route.supervised or route.time_limit_seconds is not None)
        if supervised is None
        else supervised
    )
    if not use_supervisor:
        return list(argv)
    descriptor = (
        ",".join(str(fd) for fd in route.inherited_descriptors)
        if route.inherited_descriptors
        else "-1"
    )
    limit = "none" if route.time_limit_seconds is None else str(route.time_limit_seconds)
    return [
        sys.executable,
        "-c",
        command_supervisor.BOOTSTRAP,
        command_supervisor.source_paths(),
        limit,
        descriptor,
        *argv,
    ]


@contextmanager
def _track_supervised(
    child: subprocess.Popen[bytes], supervised: bool, cancel: RunCancellation | None
) -> Iterator[None]:
    if supervised:
        with _SUPERVISED_LOCK:
            _SUPERVISED.add(child)
    if cancel is not None:
        cancel.register(child)
    try:
        yield
    finally:
        if cancel is not None:
            cancel.unregister(child)
        if supervised:
            with _SUPERVISED_LOCK:
                _SUPERVISED.discard(child)


@dataclass(frozen=True, slots=True)
class _StreamSinks:
    forwarded: Mapping[str, int]
    logs: Mapping[str, _CommandLog]
    lines: _ErrorLines | None


def _forward(
    argv: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    log_stem: Path | None,
    route: StreamRoute,
) -> int:
    cancel = current_cancellation()
    if cancel is not None:
        cancel.record_stopped_in_flight(False)
        if cancel.cancelled:
            raise CommandCancelledError("command cancelled before launch (--fail-fast)")
    forwarded = {"stderr": sys.stderr.fileno()}
    if route.stdout_target is None:
        forwarded["stdout"] = sys.stdout.fileno()
    lines = None if route.retain_stderr_line is None else _ErrorLines(route.retain_stderr_line)
    supervised = route.supervised or route.time_limit_seconds is not None or cancel is not None
    child_env = {**env, command_supervisor._PARENT_PID_ENV: str(os.getpid())} if supervised else env
    backstop = (
        None
        if route.time_limit_seconds is None
        else (route.time_limit_seconds + _SUPERVISOR_GRACE_SECONDS)
    )
    with (
        _command_logs(log_stem, tuple(forwarded)) as logs,
        subprocess.Popen(
            _launch_argv(argv, route, supervised=supervised),
            cwd=cwd,
            env=child_env,
            shell=False,
            stdout=subprocess.PIPE if route.stdout_target is None else route.stdout_target,
            stderr=subprocess.PIPE,
            pass_fds=route.inherited_descriptors,
            # The supervisor leads its own session: nothing outside it can be in its group.
            start_new_session=supervised,
        ) as child,
        _backstop(child, backstop) as expired,
        _track_supervised(child, supervised, cancel),
    ):
        sinks = _StreamSinks(forwarded, logs, lines)
        status = _pump(child, sinks, supervised, cancel)
        if (
            cancel is not None
            and cancel.was_signalled(child)
            and status in {CANCELLED_EXIT, -signal.SIGTERM}
        ):
            cancel.record_stopped_in_flight(True)
        if not expired.is_set():
            return status
        note = (
            f"command ended: it exceeded its time limit of {route.time_limit_seconds:g} seconds "
            "and its supervisor did not end it in time\n"
        )
        _write_all(forwarded["stderr"], note.encode())
        if "stderr" in logs:
            logs["stderr"].copy(note.encode())
        return TIME_LIMIT_EXIT


def _end_after_interrupt(child: subprocess.Popen[bytes], supervised: bool) -> None:
    """Stop the child when the front door is interrupted; a supervisor ends its command first."""
    if not supervised:
        child.kill()
        return
    with suppress(ProcessLookupError):
        child.send_signal(signal.SIGTERM)
    try:
        child.wait(timeout=_SUPERVISOR_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _kill_supervised(child)


def _wait_child(child: subprocess.Popen[bytes], cancel: RunCancellation | None) -> int:
    if cancel is None or not cancel.cancelled:
        return child.wait()
    try:
        return child.wait(timeout=_SUPERVISOR_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        _kill_supervised(child)
        return child.wait()


def _advance_cancel_deadline(
    child: subprocess.Popen[bytes], cancel: RunCancellation | None, deadline: float | None
) -> float | None:
    if cancel is None or not cancel.cancelled:
        return deadline
    if deadline is None:
        return time.monotonic() + _SUPERVISOR_GRACE_SECONDS
    if time.monotonic() >= deadline and child.poll() is None:
        _kill_supervised(child)
    return deadline


def _pump(
    child: subprocess.Popen[bytes],
    sinks: _StreamSinks,
    supervised: bool,
    cancel: RunCancellation | None = None,
) -> int:
    """Forward the child's streams until both close, then return its exit status."""
    pipes = {"stdout": child.stdout, "stderr": child.stderr}
    cancel_deadline: float | None = None
    with selectors.DefaultSelector() as streams:
        for stream in sinks.forwarded:
            pipe = pipes[stream]
            assert pipe is not None
            streams.register(pipe, selectors.EVENT_READ, stream)
        try:
            while streams.get_map():
                for key, _event in streams.select(None if cancel is None else _CANCEL_POLL_SECONDS):
                    # Transport chunk only; the unchanged outer limits bound total bytes.
                    chunk = os.read(key.fd, 65536)
                    if not chunk:
                        streams.unregister(key.fileobj)
                    if key.data == "stderr" and sinks.lines is not None:
                        chunk = sinks.lines.forwardable(chunk)
                    if chunk:
                        _write_all(sinks.forwarded[key.data], chunk)
                        if key.data in sinks.logs:
                            sinks.logs[key.data].copy(chunk)
                cancel_deadline = _advance_cancel_deadline(child, cancel, cancel_deadline)
            return _wait_child(child, cancel)
        except BaseException:
            _end_after_interrupt(child, supervised)
            raise


def _old_log_folders(parent: Path) -> list[Path]:
    """Folders beyond the newest twenty with nothing added for a week, oldest first."""
    folders: list[tuple[float, Path]] = []
    for path in parent.iterdir():
        try:
            if path.is_dir() and not path.is_symlink():
                folders.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            continue  # removed by a cleanup while this invocation listed the folder
    folders.sort(reverse=True)
    idle_before = time.time() - _LOG_FOLDER_IDLE_SECONDS
    return [
        folder
        for modified, folder in reversed(folders[_KEPT_LOG_FOLDERS:])
        if modified < idle_before
    ]


def fresh_log_directory(root: Path, label: str) -> Path:
    """A new folder for one invocation's per-command logs; old folders are listed, never removed.

    A log folder may belong to a change that has not landed yet, which this tool cannot know, so
    removing old folders stays with the run-folder cleanup that does know.
    """
    parent = root / "build/quality/command-logs"
    parent.mkdir(parents=True, exist_ok=True)
    old = _old_log_folders(parent)
    if old:
        listed = " ".join(map(str, old))
        print(f"command-log folders for the run-folder cleanup: {listed}", file=sys.stderr)
    return Path(tempfile.mkdtemp(prefix=f"{label}-", dir=parent))
