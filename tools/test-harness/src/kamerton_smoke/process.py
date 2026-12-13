"""Bounded literal-argv supervision of one direct child process."""

from __future__ import annotations

import hashlib
import os
import re
import selectors
import shutil
import subprocess
import sys
import time
from contextlib import suppress
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import BinaryIO, Protocol, cast

from .envelope import JsonObject, SmokeFailure, parse_json_object

RULE_CHILD_LAUNCH = "SMOKE_CHILD_LAUNCH"
RULE_CHILD_EXIT = "SMOKE_CHILD_EXIT"
RULE_CHILD_TIMEOUT = "SMOKE_CHILD_TIMEOUT"
RULE_OUTPUT_COMPLETE = "SMOKE_OUTPUT_COMPLETE"

PROCESS_RULE_IDS = frozenset(
    {RULE_CHILD_LAUNCH, RULE_CHILD_EXIT, RULE_CHILD_TIMEOUT, RULE_OUTPUT_COMPLETE}
)

_READ_SIZE = 65_536
_MAXIMUM_POLL_SECONDS = 0.025
_TERMINATE_GRACE_SECONDS = 0.25
_KILL_GRACE_SECONDS = 1.0
_DRAIN_GRACE_SECONDS = 0.25


class StagedExecutableError(ValueError):
    """A local runtime locator cannot identify its required ordinary executable."""

    def __init__(self, reason: str) -> None:
        super().__init__(
            f"{reason}. Why: a closed child needs the actual resolved host, not a caller claim. "
            "Fix: restore the existing local tool locator using the normal ordinary preparation "
            "and its installed hosts. Locator shape and executable custody are non-waivable; "
            "do not widen PATH, invent a receipt or substitute a different runtime."
        )


def _staged_tools(root: Path) -> JsonObject:
    receipt = root / "build/coverage/tmp/test-tools.json"
    if receipt.is_symlink() or not receipt.is_file():
        raise StagedExecutableError("staged test tools locator is not a regular file")
    try:
        tools = parse_json_object(receipt.read_bytes(), "staged test tools locator")
    except (OSError, SmokeFailure) as error:
        raise StagedExecutableError(str(error)) from error
    fields = {"schema", "git_executable"}
    if (
        not fields <= set(tools)
        or set(tools) - fields - {"julia_executable", "node_executable", "rust"}
        or tools.get("schema") != "kamerton.coverage-test-tools/v1"
    ):
        raise StagedExecutableError("staged test tools locator schema differs")
    for field in set(tools) - {"schema", "rust"}:
        _locator_path(tools[field])
    if "rust" in tools:
        validate_rust_fixture_tools(tools["rust"])
    return tools


def _locator_path(value: object, *, directory: bool = False) -> Path:
    path = Path(value) if isinstance(value, str) else Path()
    if (
        not path.is_absolute()
        or path.is_symlink()
        or (not path.is_dir() if directory else not path.is_file())
        or path.resolve(strict=True) != path
        or (not directory and not os.access(path, os.X_OK))
    ):
        raise StagedExecutableError(
            "staged test tools root is not canonical"
            if directory
            else "staged test tools host is not a resolved executable"
        )
    return path


def validate_rust_fixture_tools(value: object) -> dict[str, str]:
    """Validate the optional closed locator object, never a source/build proof."""
    fields = {
        "channel",
        "cargo_executable",
        "rustc_executable",
        "rustup_executable",
        "native_linker_executable",
        "native_ld_executable",
        "c_compiler_executable",
        "cargo_home",
        "rustup_home",
    }
    if (
        not isinstance(value, dict)
        or set(value) != fields
        or not all(isinstance(item, str) and item for item in value.values())
    ):
        raise StagedExecutableError("staged Rust fixture locator fields differ")
    result = {str(key): str(item) for key, item in value.items()}
    if re.fullmatch(r"[A-Za-z0-9_.-]+", result["channel"]) is None:
        raise StagedExecutableError("staged Rust fixture channel is invalid")
    for name in fields - {"channel"}:
        _locator_path(result[name], directory=name.endswith("_home"))
    return result


def staged_rust_tools(root: Path) -> dict[str, str]:
    """Resolve fixture hosts only; this local locator grants no provenance authority."""
    tools = _staged_tools(root)
    if "rust" not in tools:
        raise StagedExecutableError("staged Rust fixture locator is absent")
    return validate_rust_fixture_tools(tools["rust"])


def staged_executable(root: Path, name: str) -> Path:
    """Read the existing closed local locator; it grants no source or coverage authority."""
    tools = _staged_tools(root)
    if name not in {"git", "julia", "node"}:
        raise StagedExecutableError("staged test tools locator schema differs")
    value = tools.get(f"{name}_executable")
    if not isinstance(value, str):
        raise StagedExecutableError(f"staged {name} locator is absent")
    return Path(value)


def selected_executable(root: Path, name: str) -> str:
    """Keep ordinary PATH lookup; use the same validated locator only when it is absent."""
    executable = shutil.which(name)
    return executable if executable is not None else staged_executable(root, name).as_posix()


class TerminationStage(StrEnum):
    """Strongest direct-child action requested by the smoke supervisor."""

    NONE = "none"
    TERMINATE = "terminate"
    KILL = "kill"


@dataclass(frozen=True, slots=True)
class CapturedStream:
    """One bounded prefix plus complete byte count and digest when fully drained."""

    retained: bytes
    total_byte_count: int
    sha256: str
    truncated: bool


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """Complete diagnostic state for the directly owned child."""

    process_id: int | None
    exit_code: int | None
    launch_error: str | None
    timed_out: bool
    termination_stage: TerminationStage
    monotonic_duration_nanoseconds: int
    output_complete: bool
    stdout: CapturedStream
    stderr: CapturedStream
    child_affinity: list[int] | None = None


@dataclass(slots=True)
class _StreamCapture:
    maximum_bytes: int
    retained: bytearray
    digest: _Digest
    total_byte_count: int = 0

    @classmethod
    def create(cls, maximum_bytes: int) -> _StreamCapture:
        return cls(maximum_bytes, bytearray(), hashlib.sha256())

    def append(self, data: bytes) -> None:
        self.total_byte_count += len(data)
        self.digest.update(data)
        remaining = self.maximum_bytes - len(self.retained)
        if remaining > 0:
            self.retained.extend(data[:remaining])

    def freeze(self) -> CapturedStream:
        return CapturedStream(
            bytes(self.retained),
            self.total_byte_count,
            self.digest.hexdigest(),
            self.total_byte_count > len(self.retained),
        )


class _Digest(Protocol):
    def update(self, data: bytes) -> None:
        """Consume bytes."""

    def hexdigest(self) -> str:
        """Return a lowercase digest."""


def controlled_environment(argv: tuple[str, ...] = ()) -> dict[str, str]:
    """Return the complete deterministic environment supplied to the child."""

    executable_directory = str(Path(sys.executable).resolve().parent)
    path_entries = tuple(
        dict.fromkeys((executable_directory, "/usr/local/bin", "/usr/bin", "/bin"))
    )
    environment = {
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PATH": ":".join(path_entries),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONNOUSERSITE": "1",
        "PYTHONUTF8": "1",
        "TZ": "UTC",
    }
    if argv and Path(argv[0]).name == "kamerton-engine-cpp_hip":
        environment.update({"ROCBLAS_USE_HIPBLASLT": "0", "ROCBLAS_USE_HIPBLASLT_BATCHED": "0"})
    return environment


def run_direct_child(
    argv: tuple[str, ...],
    working_directory: Path,
    timeout_milliseconds: int,
    maximum_output_bytes: int,
) -> ProcessResult:
    """Run literal argv with no shell and bound time plus both diagnostic streams."""

    started = time.monotonic_ns()
    stdout_capture = _StreamCapture.create(maximum_output_bytes)
    stderr_capture = _StreamCapture.create(maximum_output_bytes)
    process, launch_error = _launch_child(argv, working_directory)
    if process is None:
        duration = time.monotonic_ns() - started
        empty = _StreamCapture.create(maximum_output_bytes).freeze()
        return ProcessResult(
            None,
            None,
            launch_error,
            False,
            TerminationStage.NONE,
            duration,
            True,
            empty,
            empty,
        )
    try:
        affinity = sorted(os.sched_getaffinity(process.pid))
    except OSError, AttributeError:
        affinity = None
    result = _supervise_child(
        process,
        started,
        timeout_milliseconds,
        stdout_capture,
        stderr_capture,
    )
    return replace(result, child_affinity=affinity)


def _launch_child(
    argv: tuple[str, ...],
    working_directory: Path,
) -> tuple[subprocess.Popen[bytes] | None, str | None]:
    try:
        process = subprocess.Popen(
            argv,
            cwd=working_directory,
            env=controlled_environment(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            restore_signals=True,
            shell=False,
        )
    except OSError as caught_error:
        return None, f"{type(caught_error).__name__}: {caught_error}"
    return process, None


def _supervise_child(
    process: subprocess.Popen[bytes],
    started: int,
    timeout_milliseconds: int,
    stdout_capture: _StreamCapture,
    stderr_capture: _StreamCapture,
) -> ProcessResult:
    selector = selectors.DefaultSelector()
    streams = _register_streams(selector, process, stdout_capture, stderr_capture)
    deadline = started + timeout_milliseconds * 1_000_000
    stage = TerminationStage.NONE
    try:
        timed_out, stage, output_complete = _drain_until_complete(
            process,
            selector,
            streams,
            deadline,
        )
    finally:
        _close_streams(selector, streams)
        selector.close()
        if process.poll() is None and stage is not TerminationStage.KILL:
            stage = _kill_and_wait(process)
    duration = time.monotonic_ns() - started
    return ProcessResult(
        process.pid,
        process.poll(),
        None,
        timed_out,
        stage,
        duration,
        output_complete,
        stdout_capture.freeze(),
        stderr_capture.freeze(),
    )


def _drain_until_complete(
    process: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
    streams: dict[int, tuple[BinaryIO, _StreamCapture]],
    deadline: int,
) -> tuple[bool, TerminationStage, bool]:
    timed_out = False
    stage = TerminationStage.NONE
    drain_deadline: int | None = None
    output_complete = True
    while process.poll() is None or selector.get_map():
        current_time = time.monotonic_ns()
        if process.poll() is None and current_time >= deadline:
            timed_out = True
            stage = _terminate_direct_child(process)
            if process.poll() is None:
                output_complete = False
                break
        if process.poll() is not None and drain_deadline is None:
            drain_deadline = current_time + round(_DRAIN_GRACE_SECONDS * 1_000_000_000)
        if _drain_expired(drain_deadline, current_time, selector):
            output_complete = False
            break
        next_limit = deadline if drain_deadline is None else drain_deadline
        _read_ready(selector, streams, next_limit)
    return timed_out, stage, output_complete


def _drain_expired(
    drain_deadline: int | None,
    current_time: int,
    selector: selectors.BaseSelector,
) -> bool:
    if drain_deadline is None:
        return False
    return current_time >= drain_deadline and bool(selector.get_map())


def _terminate_direct_child(process: subprocess.Popen[bytes]) -> TerminationStage:
    try:
        process.terminate()
        process.wait(timeout=_TERMINATE_GRACE_SECONDS)
        return TerminationStage.TERMINATE
    except subprocess.TimeoutExpired:
        return _kill_and_wait(process)
    except ProcessLookupError:
        return TerminationStage.TERMINATE


def _kill_and_wait(process: subprocess.Popen[bytes]) -> TerminationStage:
    with suppress(ProcessLookupError):
        process.kill()
    try:
        process.wait(timeout=_KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        # The exact child is still owned; avoid an unbounded wait while exposing failure.
        return TerminationStage.KILL
    return TerminationStage.KILL


def _register_streams(
    selector: selectors.BaseSelector,
    process: subprocess.Popen[bytes],
    stdout_capture: _StreamCapture,
    stderr_capture: _StreamCapture,
) -> dict[int, tuple[BinaryIO, _StreamCapture]]:
    result: dict[int, tuple[BinaryIO, _StreamCapture]] = {}
    for stream, capture in ((process.stdout, stdout_capture), (process.stderr, stderr_capture)):
        if stream is None:
            continue
        descriptor = stream.fileno()
        os.set_blocking(descriptor, False)
        selector.register(descriptor, selectors.EVENT_READ)
        result[descriptor] = (cast(BinaryIO, stream), capture)
    return result


def _read_ready(
    selector: selectors.BaseSelector,
    streams: dict[int, tuple[BinaryIO, _StreamCapture]],
    next_limit: int,
) -> None:
    remaining_seconds = max(0.0, (next_limit - time.monotonic_ns()) / 1_000_000_000)
    timeout = min(_MAXIMUM_POLL_SECONDS, remaining_seconds)
    for key, _mask in selector.select(timeout):
        descriptor = key.fd
        try:
            data = os.read(descriptor, _READ_SIZE)
        except BlockingIOError:
            continue
        if data:
            streams[descriptor][1].append(data)
        else:
            selector.unregister(descriptor)
            streams.pop(descriptor)[0].close()


def _close_streams(
    selector: selectors.BaseSelector,
    streams: dict[int, tuple[BinaryIO, _StreamCapture]],
) -> None:
    for descriptor in tuple(streams):
        with suppress(KeyError):
            selector.unregister(descriptor)
        streams.pop(descriptor)[0].close()


__all__ = [
    "PROCESS_RULE_IDS",
    "CapturedStream",
    "ProcessResult",
    "TerminationStage",
    "controlled_environment",
    "run_direct_child",
]
