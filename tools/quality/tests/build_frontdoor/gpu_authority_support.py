"""Shared fixtures of the GPU authority tests: separate jobs, lock probes and waiting helpers."""

from __future__ import annotations

import fcntl
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, cast

import pytest
from kamerton_build import cli, execution, generate
from kamerton_build.gpu_authority import GpuPlan, Job
from kamerton_build.registry import Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT

POLL_SECONDS = 0.02
PATIENCE_SECONDS = 30
WAITER_EXIT = 7
REAP_SECONDS = 10
# A helper process ends by itself after this long, whatever happened to its test.
HELPER_LIFETIME_SECONDS = 120
# Every helper process a test started; the fixture in conftest.py ends and checks them.
STARTED_HELPERS: list[subprocess.Popen[bytes]] = []

# A separate job: wait for the authority, hold it for a while, and log when it was held.
JOB_SCRIPT = """
import os, sys, threading, time
from pathlib import Path
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, Job

lock, log, hold_seconds, die_file, release_file = sys.argv[1:6]

def die_when_told():
    while not (die_file != "-" and Path(die_file).exists()):
        time.sleep(0.01)
    os._exit(7)

threading.Thread(target=die_when_told, daemon=True).start()

def end_after_lifetime():
    time.sleep(float(os.environ["HELPER_LIFETIME_SECONDS"]))
    os._exit(9)

# However the test that started this job ends, the job ends too.
threading.Thread(target=end_after_lifetime, daemon=True).start()

def work(_lease):
    with open(log, "a") as record:
        record.write(f"start {os.getpid()} {time.time()}\\n")
    deadline = time.time() + float(hold_seconds)
    while time.time() < deadline or (release_file != "-" and not Path(release_file).exists()):
        time.sleep(0.01)
    with open(log, "a") as record:
        record.write(f"end {os.getpid()} {time.time()}\\n")
    return 0

authority = GpuAuthority(Path(lock), poll_seconds=0.02)
raise SystemExit(authority.run(Job(DECLARED, 'job', 'dummy'), work))
"""


def shared_lock(folder: Path) -> Path:
    """The shared lock file, which must exist before any job asks for the authority."""
    lock = folder / "gpu.lock"
    if not lock.exists():
        lock.touch(mode=0o666)
        lock.chmod(0o666)
    return lock


def start_job(
    lock: Path,
    log: Path,
    *,
    hold: float = 0.0,
    die_file: Path | None = None,
    release: Path | None = None,
) -> subprocess.Popen[bytes]:
    """A job in its own process; it ends itself with WAITER_EXIT when die_file appears."""
    arguments = [
        lock,
        log,
        hold,
        "-" if die_file is None else die_file,
        "-" if release is None else release,
    ]
    helper = subprocess.Popen(
        [sys.executable, "-c", JOB_SCRIPT, *map(str, arguments)],
        cwd=ROOT,
        env={**os.environ, "HELPER_LIFETIME_SECONDS": str(HELPER_LIFETIME_SECONDS)},
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    STARTED_HELPERS.append(helper)
    return helper


def end_started_helpers() -> int:
    """End and reap every helper process still running; return how many had to be ended."""
    leftover = [helper for helper in STARTED_HELPERS if helper.poll() is None]
    for helper in leftover:
        # Each helper leads its own session, so its group is exactly the helper and its children.
        with suppress(ProcessLookupError):
            os.killpg(helper.pid, signal.SIGKILL)
    for helper in STARTED_HELPERS:
        with suppress(subprocess.TimeoutExpired):
            helper.wait(timeout=REAP_SECONDS)
    return len(leftover)


def job(scope: str) -> Job:
    return Job(scope, "row:test:0", "dummy command")


def read_records(log: Path) -> list[tuple[str, int, float]]:
    if not log.exists():
        return []
    rows = (line.split() for line in log.read_text().splitlines())
    return [(kind, int(pid), float(moment)) for kind, pid, moment in rows]


def wait_until(condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + PATIENCE_SECONDS
    while not condition():
        assert time.monotonic() < deadline, "condition not reached in time"
        time.sleep(0.01)


@contextmanager
def held_by_other(lock: Path) -> Iterator[int]:
    """Hold the lock the way an independent job does: its own open file description."""
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    fcntl.flock(descriptor, fcntl.LOCK_EX)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def is_free(lock: Path) -> bool:
    descriptor = os.open(lock, os.O_RDWR | os.O_CLOEXEC)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    finally:
        os.close(descriptor)
    return True


class _PlanRegistry:
    """Minimal registry carrying selected/shared rows for post-reentry dispatch capture."""

    def __init__(self, root: Path, rows: tuple[dict[str, Any], ...]) -> None:
        self.root = root
        self._rows = rows

    def rows_with_shared(self, rows: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
        return rows if rows else self._rows


def dispatch_native_plan(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    rows: tuple[dict[str, Any], ...] = (),
    *,
    registry: Registry | None = None,
) -> GpuPlan | None:
    """Exercise shipping post-reentry cli._dispatch_registered and capture the native GpuPlan."""
    captured: list[GpuPlan | None] = []

    def capture_native(
        _registry: Registry,
        _rows: tuple[dict[str, Any], ...],
        _verb: str,
        _route: str | None,
        options: execution.NativeOptions | None = None,
    ) -> dict[str, Any]:
        captured.append(None if options is None else options.gpu)
        return {}

    monkeypatch.setattr(execution, "validate_registered", lambda *_args: None)
    monkeypatch.setattr(generate, "verify", lambda *_args: None)
    monkeypatch.setattr(execution, "selected_quality_host", lambda _root: True)
    monkeypatch.setattr(execution, "native", capture_native)
    target_registry = (
        registry if registry is not None else cast(Registry, _PlanRegistry(ROOT, rows))
    )
    arguments = cli.parser().parse_args(argv)
    cli._dispatch_registered(arguments, target_registry, argv, rows)
    assert len(captured) == 1
    return captured[0]
