"""Run one command and end everything it started before returning.

The supervisor is a child subreaper: a process the command leaves behind, even one that started
its own session, is adopted by the supervisor and ended with the command. It also enforces the
command's time limit and ends the command when it is told to stop. It exists so that a lock held
for the command is released only when no process of the command can still use what it protects.

Usage: command_supervisor LIMIT_SECONDS INHERITED_DESCRIPTOR COMMAND...
(LIMIT_SECONDS is "none" when there is no time limit; INHERITED_DESCRIPTOR is -1 when the command
inherits none.)
"""

from __future__ import annotations

import ctypes
import importlib
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import suppress
from pathlib import Path
from types import FrameType

from kamerton_build import process_environment

TIME_LIMIT_EXIT = 124
CLEANUP_FAILED_EXIT = 125
SIGNAL_EXIT_BASE = 128
_LINUX_PR_SET_PDEATHSIG = 1
_PARENT_PID_ENV = process_environment.SUPERVISOR_PARENT_PID_ENV
_POLL_SECONDS = 0.1
# Run by `python -c`: makes the quality and harness sources importable, whatever the environment.
BOOTSTRAP = process_environment.SUPERVISOR_BOOTSTRAP


def reap_adopted(command_pid: int) -> None:
    """Reap every adopted process that has ended, except the command, which is left to Popen.

    A subreaper holds each orphan it adopts as a zombie until it reaps it, and a zombie counts
    against the container's limit on tasks, which every job on the machine shares.
    """
    while True:
        try:
            ended = os.waitid(os.P_ALL, 0, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            return
        if ended is None or ended.si_pid == command_pid:
            return
        with suppress(ChildProcessError):
            os.waitpid(ended.si_pid, 0)


def _enable_parent_death_signal(expected_parent: str | None, stops: list[int]) -> None:
    """Request SIGTERM on parent death and detect a parent that already died before prctl ran."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl(_LINUX_PR_SET_PDEATHSIG, int(signal.SIGTERM))
    if expected_parent and expected_parent.isdecimal() and os.getppid() != int(expected_parent):
        stops.append(signal.SIGTERM)


def _parse_inherited_descriptors(raw: str) -> tuple[int, ...]:
    if raw == "-1":
        return ()
    return tuple(int(part) for part in raw.split(",") if part and int(part) >= 0)


def main(arguments: Sequence[str]) -> int:
    limit_seconds, descriptor, *command = arguments
    supervision = importlib.import_module("kamerton_benchmark.supervision.process_supervision")
    supervision.enable_subreaper()
    stops: list[int] = []

    def remember_stop(number: int, _frame: FrameType | None) -> None:
        stops.append(number)

    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, remember_stop)
    expected_parent = os.environ.pop(_PARENT_PID_ENV, None)
    _enable_parent_death_signal(expected_parent, stops)
    if stops:
        return SIGNAL_EXIT_BASE + stops[0]
    inherited = _parse_inherited_descriptors(descriptor)
    # The command leads its own session, so ending its group never touches this process.
    process = subprocess.Popen(command, pass_fds=inherited, start_new_session=True)
    deadline = None if limit_seconds == "none" else (time.monotonic() + float(limit_seconds))
    while (
        process.returncode is None
        and not stops
        and (deadline is None or time.monotonic() < deadline)
    ):
        try:
            process.wait(timeout=_POLL_SECONDS)
        except subprocess.TimeoutExpired:
            reap_adopted(process.pid)
    ended_early = process.returncode is None
    status = supervision.terminate_descendants(process, {process.pid}, terminate=ended_early)
    if status == "linux_subreaper_procfs_cleanup_failed":
        print("command ended: a process it started could not be stopped", file=sys.stderr)
        return CLEANUP_FAILED_EXIT
    if status == "linux_subreaper_procfs_survivors_terminated":
        print(
            "command ended: processes it started were still running and were stopped",
            file=sys.stderr,
        )
    if ended_early and stops:
        return SIGNAL_EXIT_BASE + stops[0]
    if ended_early:
        print(
            f"command ended: it exceeded its time limit of {float(limit_seconds):g} seconds",
            file=sys.stderr,
        )
        return TIME_LIMIT_EXIT
    returncode = process.returncode
    return SIGNAL_EXIT_BASE - returncode if returncode < 0 else returncode


def children_of(parent: int) -> list[int]:
    """Return processes whose parent is the given PID (a supervisor's command and orphans)."""
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            text = (entry / "stat").read_text(encoding="ascii")
            if int(text[text.rfind(")") + 2 :].split()[1]) == parent:
                found.append(int(entry.name))
        except OSError, ValueError, IndexError:
            continue
    return found


def kill_supervised(
    supervisor: subprocess.Popen[bytes], *, scans: int, pause_seconds: float
) -> None:
    """Last resort: end the command and what it started, then the supervisor itself."""
    for _round in range(scans):
        children = children_of(supervisor.pid)
        if not children:
            break
        for pid in children:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(pause_seconds)
    with suppress(ProcessLookupError):
        os.killpg(supervisor.pid, signal.SIGKILL)


def source_paths() -> str:
    """The folders that hold this package and the harness, for the bootstrap argument."""
    quality_source = Path(__file__).resolve().parent.parent
    harness_source = quality_source.parent.parent / "test-harness" / "src"
    root = quality_source.parent.parent.parent
    folders = (quality_source, harness_source, root / "canonical-reference" / "src")
    return os.pathsep.join(str(folder) for folder in folders)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
