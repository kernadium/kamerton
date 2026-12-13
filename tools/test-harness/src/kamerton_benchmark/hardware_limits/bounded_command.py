"""Isolated subreaper child supervisor for bounded probe build and pre-check commands."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import cast

from ..jsonio import JsonObject
from ..supervision.process_supervision import (
    CLEAN_DESCENDANTS_STATUS,
    CLEANUP_FAILED_STATUS,
    drain_bounded,
    enable_subreaper,
    terminate_descendants,
)

_TIMEOUT_EXIT_CODE = 124
_CLEANUP_FAILED_EXIT_CODE = 125
_DEFAULT_CANCEL_EXIT_CODE = 143
_SUPERVISOR_CLEANUP_GRACE_SECONDS = 30.0
_SUPERVISOR_MODULE = "kamerton_benchmark.hardware_limits.bounded_command"
_POSTFLIGHT_CANCEL_REASON = "native acquisition cancelled before evidence admission"
_TERMINAL_FAILURE_STATUSES = frozenset(
    {"failed", "honestly_refused", "usage_or_configuration_error"}
)

type DrainFn = Callable[
    [subprocess.Popen[bytes], float, Callable[[], bool]],
    tuple[bytes, bytes, str, set[int]],
]
type CleanupFn = Callable[[subprocess.Popen[bytes], set[int], bool], str]


@dataclass(frozen=True, slots=True)
class _SupervisionHooks:
    cancelled: Callable[[], bool] = lambda: False
    drain_fn: DrainFn = lambda proc, timeout, stop: drain_bounded(proc, timeout, cancelled=stop)
    cleanup_fn: CleanupFn = lambda proc, tracked, term: terminate_descendants(
        proc, tracked, terminate=term
    )


def _supervisor_environment() -> dict[str, str]:
    package_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    parts = [part for part in existing.split(os.pathsep) if part]
    if package_root not in parts:
        env["PYTHONPATH"] = os.pathsep.join([package_root, *parts]) if parts else package_root
    return env


def _append_detail(stderr_text: str, detail: str) -> str:
    stripped = stderr_text.strip()
    return f"{stripped}\n{detail}" if stripped else detail


def _run_supervised_target(
    argv: Sequence[str],
    cwd: Path,
    timeout_seconds: float,
    *,
    hooks: _SupervisionHooks = _SupervisionHooks(),
) -> JsonObject:
    """Run one target command inside the isolated supervisor process and join its subtree."""
    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        return {
            "outcome": "launch_failed",
            "exit_code": 127,
            "cleanup": CLEAN_DESCENDANTS_STATUS,
            "stdout": "",
            "stderr": f"failed to launch {argv[0]}: {error}",
        }
    tracked: set[int] = set()
    outcome = "completed"
    stdout_bytes = b""
    stderr_bytes = b""
    try:
        stdout_bytes, stderr_bytes, outcome, tracked = hooks.drain_fn(
            process, timeout_seconds, hooks.cancelled
        )
    finally:
        needs_term = outcome != "completed" or process.poll() is None
        cleanup = hooks.cleanup_fn(process, tracked, needs_term)
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()
    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")
    if cleanup == CLEANUP_FAILED_STATUS:
        return {
            "outcome": "cleanup_failed",
            "exit_code": _CLEANUP_FAILED_EXIT_CODE,
            "cleanup": cleanup,
            "stdout": stdout_text,
            "stderr": _append_detail(stderr_text, f"owned descendant cleanup failed ({cleanup})"),
        }
    if outcome == "cancelled":
        return {
            "outcome": "cancelled",
            "exit_code": _DEFAULT_CANCEL_EXIT_CODE,
            "cleanup": cleanup,
            "stdout": stdout_text,
            "stderr": _append_detail(stderr_text, f"command cancelled (cleanup={cleanup})"),
        }
    if outcome != "completed":
        suffix = f"command {outcome} after {timeout_seconds:.1f}s (cleanup={cleanup})"
        return {
            "outcome": outcome,
            "exit_code": _TIMEOUT_EXIT_CODE,
            "cleanup": cleanup,
            "stdout": stdout_text,
            "stderr": _append_detail(stderr_text, suffix),
        }
    exit_code = process.returncode if process.returncode is not None else 1
    return {
        "outcome": "completed",
        "exit_code": exit_code,
        "cleanup": cleanup,
        "stdout": stdout_text,
        "stderr": stderr_text,
    }


def _parse_supervisor_payload(
    argv: Sequence[str],
    raw_streams: tuple[bytes, bytes],
    supervisor_code: int | None,
    received_signals: list[int],
) -> subprocess.CompletedProcess[str]:
    raw_stdout, raw_stderr = raw_streams
    text = raw_stdout.decode("utf-8", errors="replace").strip()
    try:
        parsed_obj = json.loads(text) if text else None
    except json.JSONDecodeError:
        parsed_obj = None
    if not isinstance(parsed_obj, dict):
        detail = raw_stderr.decode("utf-8", errors="replace").strip() or text
        message = f"bounded supervisor exited {supervisor_code} without valid verdict: {detail}"
        return subprocess.CompletedProcess(tuple(argv), _CLEANUP_FAILED_EXIT_CODE, "", message)
    verdict = cast(JsonObject, parsed_obj)
    cleanup = verdict.get("cleanup")
    outcome = verdict.get("outcome")
    raw_code = verdict.get("exit_code")
    exit_code = raw_code if type(raw_code) is int else _CLEANUP_FAILED_EXIT_CODE
    raw_stdout_val = verdict.get("stdout")
    raw_stderr_val = verdict.get("stderr")
    stdout_text = raw_stdout_val if isinstance(raw_stdout_val, str) else ""
    stderr_text = raw_stderr_val if isinstance(raw_stderr_val, str) else ""
    if cleanup == CLEANUP_FAILED_STATUS or outcome == "cleanup_failed":
        code = exit_code if exit_code != 0 else _CLEANUP_FAILED_EXIT_CODE
        return subprocess.CompletedProcess(tuple(argv), code, stdout_text, stderr_text)
    if outcome == "cancelled":
        sig_code = 128 + received_signals[0] if received_signals else _DEFAULT_CANCEL_EXIT_CODE
        return subprocess.CompletedProcess(tuple(argv), sig_code, stdout_text, stderr_text)
    if supervisor_code != 0 and exit_code == 0:
        return subprocess.CompletedProcess(
            tuple(argv),
            _CLEANUP_FAILED_EXIT_CODE,
            stdout_text,
            _append_detail(stderr_text, f"bounded supervisor exited {supervisor_code}"),
        )
    return subprocess.CompletedProcess(tuple(argv), exit_code, stdout_text, stderr_text)


@contextmanager
def _forward_parent_stops(supervisor_pid: int) -> Iterator[list[int]]:
    received_signals: list[int] = []
    if threading.current_thread() is not threading.main_thread():
        yield received_signals
        return
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}

    def _forward(signum: int, _frame: FrameType | None) -> None:
        if not received_signals:
            with suppress(ProcessLookupError, PermissionError):
                os.kill(supervisor_pid, signal.SIGTERM)
        received_signals.append(signum)

    try:
        for sig in previous:
            signal.signal(sig, _forward)
        yield received_signals
    finally:
        for sig, prior in previous.items():
            signal.signal(sig, prior)
        if received_signals:
            first_sig = signal.Signals(received_signals[0])
            prior_handler = previous.get(first_sig)
            if callable(prior_handler) and prior_handler is not signal.default_int_handler:
                prior_handler(received_signals[0], None)


def run_bounded_command(
    argv: Sequence[str],
    cwd: Path,
    *,
    timeout_seconds: float,
) -> subprocess.CompletedProcess[str]:
    """Execute one subprocess under an isolated subreaper child that never signals siblings."""
    if not argv or timeout_seconds <= 0:
        return subprocess.CompletedProcess(tuple(argv), 2, "", "invalid bounded command arguments")
    request = json.dumps(
        {"argv": list(argv), "cwd": str(cwd), "timeout_seconds": float(timeout_seconds)}
    ).encode("utf-8")
    try:
        supervisor = subprocess.Popen(
            (sys.executable, "-m", _SUPERVISOR_MODULE),
            cwd=cwd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_supervisor_environment(),
            start_new_session=True,
        )
    except OSError as error:
        return subprocess.CompletedProcess(
            tuple(argv), 127, "", f"failed to launch bounded supervisor: {error}"
        )
    outer_timeout = timeout_seconds + _SUPERVISOR_CLEANUP_GRACE_SECONDS
    with _forward_parent_stops(supervisor.pid) as received_signals:
        try:
            raw_out, raw_err = supervisor.communicate(input=request, timeout=outer_timeout)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(supervisor.pid, signal.SIGKILL)
            raw_out, raw_err = supervisor.communicate()
            return subprocess.CompletedProcess(
                tuple(argv),
                _CLEANUP_FAILED_EXIT_CODE,
                "",
                _append_detail(
                    raw_err.decode("utf-8", errors="replace"),
                    "bounded command supervisor timed out during cleanup",
                ),
            )
    return _parse_supervisor_payload(
        argv, (raw_out, raw_err), supervisor.returncode, received_signals
    )


@contextmanager
def operator_stop_flag() -> Iterator[Callable[[], bool]]:
    """Observe SIGINT/SIGTERM across a campaign pass so stops halt dispatch cleanly."""
    requested = False

    def _handle(_number: int, _frame: FrameType | None) -> None:
        nonlocal requested
        requested = True

    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig in previous:
            signal.signal(sig, _handle)
        yield lambda: requested
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def is_operator_stop_receipt(receipt: JsonObject) -> bool:
    """Distinguish operator SIGINT/SIGTERM cancellation from a fitness-guard failure."""
    if receipt.get("guard_failure") is not None:
        return False
    if receipt.get("outcome") == "cancelled":
        return True
    admission_failure = receipt.get("admission_failure")
    return (
        isinstance(admission_failure, str)
        and _POSTFLIGHT_CANCEL_REASON in admission_failure.casefold()
    )


def classify_terminal_failure_receipt(receipt: JsonObject) -> tuple[int, str] | None:
    """Return exact (exit_code, reason) ONLY for recognized terminal failure receipts."""
    status = receipt.get("status")
    raw_exit = receipt.get("exit_code")
    if not isinstance(status, str) or status not in _TERMINAL_FAILURE_STATUSES:
        return None
    if type(raw_exit) is not int:
        return None
    admission = receipt.get("admission_failure")
    if isinstance(admission, str) and admission.strip():
        return raw_exit, f"admission_failure: {admission.strip()}"
    guard = receipt.get("guard_failure")
    if isinstance(guard, str) and guard.strip():
        return raw_exit, f"guard_failure: {guard.strip()}"
    for key in ("reason_code", "reason"):
        value = receipt.get(key)
        if isinstance(value, str) and value.strip():
            return raw_exit, value.strip()
    return raw_exit, status


def _supervisor_main() -> int:
    enable_subreaper()
    stop_requested = False

    def _mark_cancelled(_signum: int, _frame: FrameType | None) -> None:
        nonlocal stop_requested
        stop_requested = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _mark_cancelled)
    raw = sys.stdin.buffer.read().decode("utf-8")
    payload = cast(JsonObject, json.loads(raw))
    argv = [str(item) for item in cast(list[object], payload["argv"])]
    cwd = Path(str(payload["cwd"]))
    timeout_seconds = float(cast(int | float, payload["timeout_seconds"]))
    result = _run_supervised_target(
        argv, cwd, timeout_seconds, hooks=_SupervisionHooks(cancelled=lambda: stop_requested)
    )
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_supervisor_main())

__all__ = [
    "classify_terminal_failure_receipt",
    "is_operator_stop_receipt",
    "operator_stop_flag",
    "run_bounded_command",
]
