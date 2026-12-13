"""CLI entrypoint for the machine-wide GPU authority (`python -m kamerton_build.gpu_authority`).

Provides one shared authority entrypoint for both the build tool and external wrappers such as
shared/tools/gpu-run so slot accounting, exclusive drain markers, descriptor inheritance, and
overlap solo reruns never diverge.

Usage:
    python -m kamerton_build.gpu_authority run [--exclusive] [--lane NAME] [--limit SECONDS]
        [--priority N] [--rerun-on-overlap] [--] COMMAND [ARGS...]
    python -m kamerton_build.gpu_authority status [--json]
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from types import FrameType
from typing import Any, NoReturn

from . import gpu_authority, gpu_slots, process_environment
from .registry import BuildError

_SIGNAL_EXIT_BASE = 128
_TIME_LIMIT_EXIT = 124
_KILL_GRACE_SECONDS = 5.0
_WAIT_POLL_SECONDS = 0.1
_STOP_SIGNALS = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)


class _CliParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        raise BuildError(message, 2)


def _build_parser() -> _CliParser:
    parser = _CliParser(
        prog="python -m kamerton_build.gpu_authority",
        description="Run a command under the machine-wide GPU counter or inspect its status.",
    )
    subparsers = parser.add_subparsers(dest="verb", required=True)
    run_parser = subparsers.add_parser("run", help="run COMMAND under the GPU authority")
    run_parser.add_argument(
        "--exclusive",
        action="store_true",
        help="drain active shared slots and hold the GPU exclusively",
    )
    run_parser.add_argument(
        "--lane",
        default=None,
        help="short job/lane label recorded in slot metadata and the authority log",
    )
    run_parser.add_argument(
        "--limit",
        type=float,
        default=None,
        metavar="SECONDS",
        help="time limit in seconds for the supervised command",
    )
    run_parser.add_argument(
        "--priority",
        type=int,
        default=None,
        metavar="N",
        help="queue priority (higher goes first; default 0)",
    )
    run_parser.add_argument(
        "--rerun-on-overlap",
        action="store_true",
        help="rerun once alone (exclusive) when a shared command exits nonzero after overlap",
    )
    run_parser.add_argument(
        "command",
        nargs=argparse.REMAINDER,
        help="command and arguments to run (optionally preceded by --)",
    )
    status_parser = subparsers.add_parser("status", help="show current GPU authority status")
    status_parser.add_argument("--json", action="store_true", help="emit compact JSON status")
    return parser


def _supervisor_sources() -> str | None:
    try:
        supervisor = importlib.import_module("kamerton_quality.command_supervisor")
        importlib.import_module("kamerton_benchmark.supervision.process_supervision")
    except ModuleNotFoundError:
        return None
    return str(supervisor.source_paths())


def _child_environment(lease: gpu_authority.Lease) -> dict[str, str]:
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in process_environment.GPU_AUTHORITY_VARIABLES
    }
    env["KAMERTON_GPU_RUN_MODE"] = lease.mode
    if lease.slot is not None:
        env["KAMERTON_GPU_SLOT"] = str(lease.slot)
    else:
        env.pop("KAMERTON_GPU_SLOT", None)
    if lease.solo_rerun:
        env["KAMERTON_GPU_SOLO_RERUN"] = "1"
    else:
        env.pop("KAMERTON_GPU_SOLO_RERUN", None)
    return env


def _spawn_process(
    command: list[str],
    lease: gpu_authority.Lease,
    child_env: dict[str, str],
) -> tuple[subprocess.Popen[bytes], bool]:
    sources = _supervisor_sources()
    if sources is not None:
        fd_arg = ",".join(str(fd) for fd in lease.descriptors) or "-1"
        argv = [
            sys.executable,
            "-c",
            process_environment.SUPERVISOR_BOOTSTRAP,
            sources,
            str(lease.time_limit_seconds),
            fd_arg,
            *command,
        ]
        env = {**child_env, process_environment.SUPERVISOR_PARENT_PID_ENV: str(os.getpid())}
        return (
            subprocess.Popen(
                argv,
                env=env,
                pass_fds=lease.descriptors,
                start_new_session=True,
            ),
            True,
        )
    return (
        subprocess.Popen(
            command,
            env=child_env,
            pass_fds=lease.descriptors,
            start_new_session=True,
        ),
        False,
    )


def _terminate_process_tree(process: subprocess.Popen[bytes], *, supervised: bool) -> None:
    if supervised:
        with suppress(ProcessLookupError):
            process.send_signal(signal.SIGTERM)
        try:
            process.wait(timeout=_KILL_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        return
    for sig, wait_seconds in (
        (signal.SIGTERM, _KILL_GRACE_SECONDS),
        (signal.SIGKILL, None),
    ):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        try:
            process.wait(timeout=wait_seconds)
            return
        except subprocess.TimeoutExpired:
            continue


def _current_stop(stop_signal: Sequence[int | None]) -> int | None:
    return stop_signal[0]


def _run_supervised_child(
    command: list[str],
    lease: gpu_authority.Lease,
    stop_signal: list[int | None],
) -> int:
    stopped = _current_stop(stop_signal)
    if stopped is not None:
        return _SIGNAL_EXIT_BASE + stopped
    child_env = _child_environment(lease)
    try:
        process, supervised = _spawn_process(command, lease, child_env)
    except OSError as error:
        print(f"gpu_authority: {error}", file=sys.stderr, flush=True)
        return 127 if isinstance(error, FileNotFoundError) else 126
    deadline = time.monotonic() + lease.time_limit_seconds
    timed_out = False
    while _current_stop(stop_signal) is None and process.poll() is None:
        if not supervised and time.monotonic() >= deadline:
            timed_out = True
            break
        try:
            process.wait(timeout=_WAIT_POLL_SECONDS)
            break
        except subprocess.TimeoutExpired:
            continue
    if process.poll() is None:
        _terminate_process_tree(process, supervised=supervised)
    stopped = _current_stop(stop_signal)
    if stopped is not None:
        return _SIGNAL_EXIT_BASE + stopped
    if timed_out:
        return _TIME_LIMIT_EXIT
    returncode = process.returncode if process.returncode is not None else 1
    return _SIGNAL_EXIT_BASE - returncode if returncode < 0 else returncode


def _run_once(
    authority: gpu_authority.GpuAuthority,
    job: gpu_authority.Job,
    command: list[str],
    stop_signal: list[int | None],
) -> tuple[int, gpu_authority.Lease]:
    with authority.held(job) as lease:
        stopped = _current_stop(stop_signal)
        if stopped is not None or gpu_authority.INTERRUPTED.is_set():
            code = _SIGNAL_EXIT_BASE + (stopped or int(signal.SIGTERM))
            lease.exit_status = code
            return code, lease
        code = _run_supervised_child(command, lease, stop_signal)
        lease.exit_status = code
    return code, lease


def _handle_run(args: argparse.Namespace) -> int:
    command = list(args.command)
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        raise BuildError("run requires a COMMAND to execute.", 2)
    authority = gpu_authority.from_environment(args.limit, args.priority)
    if authority is None:
        raise BuildError(f"The GPU authority is off: {gpu_authority.SWITCH} is not set.", 2)
    gpu_authority.refuse_inherited_holder(authority.lock_path)
    authority.require_lock_file()
    exclusive = bool(args.exclusive) or gpu_slots.is_gpu_timing_command("", "", command)
    label = args.lane or os.environ.get("KAMERTON_LANE") or Path.cwd().name
    command_summary = gpu_authority.command_text(command)
    job = gpu_authority.Job(
        gpu_authority.DECLARED,
        label,
        command_summary,
        exclusive=exclusive,
    )
    stop_signal: list[int | None] = [None]
    on_main = threading.current_thread() is threading.main_thread()

    def on_stop(signum: int, _frame: FrameType | None) -> None:
        if stop_signal[0] is None:
            stop_signal[0] = signum
        gpu_authority.INTERRUPTED.set()

    gpu_authority.INTERRUPTED.clear()
    previous = {sig: signal.signal(sig, on_stop) for sig in _STOP_SIGNALS} if on_main else {}
    try:
        code, lease = _run_once(authority, job, command, stop_signal)
        if (
            args.rerun_on_overlap
            and stop_signal[0] is None
            and code < _SIGNAL_EXIT_BASE
            and gpu_slots.should_rerun_solo(
                lease.mode,
                overlapped=lease.overlapped,
                observed_exit=code,
                cancelled=gpu_authority.INTERRUPTED.is_set(),
            )
        ):
            print(
                f"GPU authority: {label} failed under overlap (exit {code}); "
                "rerunning once alone (exclusive)",
                file=sys.stderr,
                flush=True,
            )
            solo_job = gpu_authority.Job(
                gpu_authority.DECLARED,
                label,
                command_summary,
                exclusive=True,
                solo_rerun=True,
            )
            solo_code, _solo_lease = _run_once(authority, solo_job, command, stop_signal)
            if solo_code == 0:
                print(
                    f"GPU authority: {label} passed on solo rerun after overlap failure "
                    f"(first exit {code}); overlap failure remains logged",
                    file=sys.stderr,
                    flush=True,
                )
            return solo_code
        return code
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def _handle_status(args: argparse.Namespace) -> int:
    authority = gpu_authority.from_environment(None)
    if authority is None:
        raise BuildError(f"The GPU authority is off: {gpu_authority.SWITCH} is not set.", 2)
    authority.require_lock_file()
    report: dict[str, Any] = gpu_authority.status(authority)
    if args.json:
        print(json.dumps(report, sort_keys=True))
    else:
        print(json.dumps(report, sort_keys=True, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for `python -m kamerton_build.gpu_authority`."""
    try:
        args = _build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
        if args.verb == "status":
            return _handle_status(args)
        return _handle_run(args)
    except BuildError as error:
        print(str(error), file=sys.stderr, flush=True)
        return error.code
