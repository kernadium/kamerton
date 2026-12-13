"""Machine-level concurrency controls: memory-reserve gating, thread caps, and timing exclusion."""

from __future__ import annotations

import os
import re
import shlex
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path

from kamerton_build import process_environment

from . import lane_locks

MEMORY_RESERVE_SETTING = "KAMERTON_MEMORY_RESERVE_MIB"
# Keep 16 GiB available by default so parallel lanes leave room for the host desktop and OS.
DEFAULT_MEMORY_RESERVE_MIB = 16 * 1024
# Charge 4 GiB per newly admitted lane until it has settled so simultaneous starts cannot stampede.
DEFAULT_LANE_FOOTPRINT_MIB = 4 * 1024
DEFAULT_SETTLE_SECONDS = 15.0
CRITICAL_MEMORY_FLOOR_RATIO = 0.5
MEMORY_POLL_SECONDS = 0.25
MEMORY_NOTICE_SECONDS = 30.0
_KIB = 1024
_MIB = 1024 * 1024

THREAD_BOUND_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "GOTO_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "RAYON_NUM_THREADS",
    "CARGO_BUILD_JOBS",
    "CMAKE_BUILD_PARALLEL_LEVEL",
    "JULIA_NUM_THREADS",
    "DOTNET_PROCESSOR_COUNT",
    "MOJO_TEST_JOBS",
)
_PINNED_NUMERICS_MARKERS = ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")
_MEMINFO_MIN_FIELDS = 2
_MEMINFO_PATH = Path("/proc/meminfo")
_PROC_CGROUP_PATH = Path("/proc/self/cgroup")
_CGROUP_ROOT = Path("/sys/fs/cgroup")

_COORDINATOR: ContextVar[LaneCoordinator | None] = ContextVar(
    "kamerton_lane_coordinator", default=None
)
_THREAD_LIMIT: ContextVar[int | None] = ContextVar("kamerton_command_thread_limit", default=None)


def memory_reserve_bytes() -> int:
    """Required MemAvailable reserve before launching additional parallel lanes."""
    raw = os.environ.get(MEMORY_RESERVE_SETTING)
    if raw is None:
        return DEFAULT_MEMORY_RESERVE_MIB * _MIB
    if re.fullmatch(r"[1-9][0-9]*", raw) is None:
        raise ValueError(
            f"{MEMORY_RESERVE_SETTING} must be a positive whole number of MiB; found {raw!r}"
        )
    return int(raw) * _MIB


def _self_cgroup_relative(proc_cgroup_path: Path) -> Path:
    try:
        for line in proc_cgroup_path.read_text(encoding="ascii").splitlines():
            if line.startswith("0::"):
                return Path(line[3:].lstrip("/"))
    except OSError:
        pass
    return Path()


def _inactive_file_bytes(stat_path: Path) -> int:
    try:
        for line in stat_path.read_text(encoding="ascii").splitlines():
            if line.startswith("inactive_file "):
                parts = line.split()
                if len(parts) >= _MEMINFO_MIN_FIELDS and parts[1].isdigit():
                    return int(parts[1])
    except OSError:
        pass
    return 0


def _cgroup_available_bytes(
    cgroup_root: Path = _CGROUP_ROOT,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
) -> int | None:
    """Tightest cgroup v2 headroom along this process's cgroup hierarchy, excluding page cache."""
    root = cgroup_root.resolve()
    leaf = (root / _self_cgroup_relative(proc_cgroup_path)).resolve()
    if not leaf.is_relative_to(root):
        leaf = root
    tightest: int | None = None
    current_dir = leaf
    while True:
        try:
            limit_text = (current_dir / "memory.max").read_text(encoding="ascii").strip()
            if limit_text and limit_text != "max":
                limit = int(limit_text)
                usage = int((current_dir / "memory.current").read_text(encoding="ascii").strip())
                reclaimable = _inactive_file_bytes(current_dir / "memory.stat")
                headroom = max(0, limit - max(0, usage - reclaimable))
                tightest = headroom if tightest is None else min(tightest, headroom)
        except OSError, ValueError:
            pass
        if current_dir in {root, current_dir.parent}:
            break
        current_dir = current_dir.parent
    return tightest


def read_mem_available_bytes(
    meminfo_path: Path = _MEMINFO_PATH,
    *,
    cgroup_root: Path = _CGROUP_ROOT,
    proc_cgroup_path: Path = _PROC_CGROUP_PATH,
) -> int:
    """Read current MemAvailable in bytes, bounded by cgroup v2 headroom when present."""
    for line in meminfo_path.read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) < _MEMINFO_MIN_FIELDS or not parts[1].isdigit():
                raise ValueError(f"malformed MemAvailable line: {line!r}")
            available = int(parts[1]) * _KIB
            cgroup = _cgroup_available_bytes(cgroup_root, proc_cgroup_path)
            return available if cgroup is None else min(available, cgroup)
    raise ValueError(f"MemAvailable missing from {meminfo_path}")


def threads_per_command(lanes: int) -> int:
    """Bound per-command threads so concurrent lanes stay within the attested CPU affinity."""
    available_cpus = len(os.sched_getaffinity(0))
    return max(1, available_cpus // max(1, lanes))


def _uses_pinned_numerics(parsed: process_environment.EnvPrefix, env: Mapping[str, str]) -> bool:
    return any(marker in env or marker in parsed.assignments for marker in _PINNED_NUMERICS_MARKERS)


def _clamp_makeflags(existing: str | None, max_threads: int) -> str:
    if not existing:
        return f"-j{max_threads}"
    tokens = shlex.split(existing)
    updated: list[str] = []
    saw_jobs = False
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token in {"-j", "--jobs"}:
            saw_jobs = True
            if index + 1 < len(tokens) and tokens[index + 1].isdigit():
                bound = (
                    min(int(tokens[index + 1]), max_threads)
                    if int(tokens[index + 1]) > 0
                    else max_threads
                )
                updated.append(f"-j{bound}")
                index += 2
            else:
                updated.append(f"-j{max_threads}")
                index += 1
        elif token.startswith("-j") and token[2:].isdigit():
            saw_jobs = True
            val = int(token[2:])
            updated.append(f"-j{min(val, max_threads) if val > 0 else max_threads}")
            index += 1
        elif token.startswith("--jobs=") and token.split("=", 1)[1].isdigit():
            saw_jobs = True
            val = int(token.split("=", 1)[1])
            updated.append(f"--jobs={min(val, max_threads) if val > 0 else max_threads}")
            index += 1
        else:
            updated.append(token)
            index += 1
    if not saw_jobs:
        updated.append(f"-j{max_threads}")
    return shlex.join(updated)


def apply_thread_bounds(
    argv: Sequence[str], env: Mapping[str, str], max_threads: int
) -> dict[str, str]:
    """Clamp thread-count variables and MAKEFLAGS without weakening stricter explicit pins."""
    child = dict(env)
    parsed = process_environment.parse_env_prefix(argv)
    if max_threads <= 0 or _uses_pinned_numerics(parsed, env):
        return child
    for name in THREAD_BOUND_VARIABLES:
        if name in parsed.unset:
            continue
        existing = parsed.assignments.get(name, child.get(name))
        if existing is not None and existing.isdigit() and 0 < int(existing) <= max_threads:
            continue
        child[name] = str(max_threads)
    if "MAKEFLAGS" not in parsed.unset:
        child["MAKEFLAGS"] = _clamp_makeflags(
            parsed.assignments.get("MAKEFLAGS", child.get("MAKEFLAGS")), max_threads
        )
    return child


@dataclass
class MemoryGate:
    """Throttle parallel lanes below reserve and charge an expected footprint for fresh starts."""

    reserve_bytes: int
    critical_floor_bytes: int | None = None
    lane_footprint_bytes: int = DEFAULT_LANE_FOOTPRINT_MIB * _MIB
    settle_seconds: float = DEFAULT_SETTLE_SECONDS
    read_available: Callable[[], int] = read_mem_available_bytes
    clock: Callable[[], float] = time.perf_counter
    poll_seconds: float = MEMORY_POLL_SECONDS
    notice_seconds: float = MEMORY_NOTICE_SECONDS
    _active_admissions: dict[int, float] = field(default_factory=dict, init=False)
    _next_token: int = field(default=0, init=False)
    _condition: threading.Condition = field(default_factory=threading.Condition, init=False)

    def _floor(self) -> int:
        if self.critical_floor_bytes is not None:
            return self.critical_floor_bytes
        return int(self.reserve_bytes * CRITICAL_MEMORY_FLOOR_RATIO)

    def _pending_charge(self, now: float) -> int:
        unsettled = sum(
            1
            for admitted_at in self._active_admissions.values()
            if (now - admitted_at) < self.settle_seconds
        )
        return unsettled * self.lane_footprint_bytes

    def _can_admit(self, available: int, now: float) -> tuple[bool, int, int]:
        if not self._active_admissions:
            floor = self._floor()
            return available >= floor, available, floor
        projected = available - self._pending_charge(now) - self.lane_footprint_bytes
        return projected >= self.reserve_bytes, projected, self.reserve_bytes

    @contextmanager
    def slot(self, *, cancel: threading.Event | None = None) -> Iterator[None]:
        noticed: float | None = None
        with self._condition:
            while True:
                lane_locks.check_wait_stop(cancel)
                now = self.clock()
                admitted, projected, threshold = self._can_admit(self.read_available(), now)
                if admitted:
                    self._next_token += 1
                    token = self._next_token
                    self._active_admissions[token] = now
                    break
                if noticed is None:
                    noticed = now
                elif now - noticed >= self.notice_seconds:
                    noticed = now
                    active_count = len(self._active_admissions)
                    print(
                        f"waiting for available memory ({projected // _MIB} MiB projected < "
                        f"{threshold // _MIB} MiB reserve; active lanes={active_count})",
                        file=sys.stderr,
                        flush=True,
                    )
                self._condition.wait(timeout=self.poll_seconds)
        try:
            yield
        finally:
            with self._condition:
                self._active_admissions.pop(token, None)
                self._condition.notify_all()

    @contextmanager
    def try_slot(self) -> Iterator[bool]:
        token: int | None = None
        with self._condition:
            now = self.clock()
            admitted, _, _ = self._can_admit(self.read_available(), now)
            if admitted:
                self._next_token += 1
                token = self._next_token
                self._active_admissions[token] = now
        if token is None:
            yield False
            return
        try:
            yield True
        finally:
            with self._condition:
                self._active_admissions.pop(token, None)
                self._condition.notify_all()

    def wait_until_ready(self, *, cancel: threading.Event | None = None) -> None:
        with self._condition:
            while True:
                lane_locks.check_wait_stop(cancel)
                admitted, _, _ = self._can_admit(self.read_available(), self.clock())
                if admitted:
                    return
                self._condition.wait(timeout=self.poll_seconds)


class _LaneBusyRetryError(Exception):
    """Internal signal to release gpu.lock and re-wait when lane/memory became busy mid-race."""


class LaneCoordinator:
    """Coordinate timing exclusion, turnstile lane lock, and memory-reserve throttling."""

    def __init__(
        self,
        *,
        memory_gate: MemoryGate,
        lock_path: Path | None = None,
    ) -> None:
        self.memory_gate = memory_gate
        self.lock_path = lock_path
        self._rwlock = lane_locks.FairRWLock()
        self._cross_lock = None if lock_path is None else lane_locks.CrossProcessLaneLock(lock_path)

    @contextmanager
    def acquire(self, *, exclusive: bool, cancel: threading.Event | None = None) -> Iterator[None]:
        with ExitStack() as stack:
            if exclusive:
                stack.enter_context(self._rwlock.exclusive(cancel=cancel))
            else:
                stack.enter_context(self._rwlock.shared(cancel=cancel))
            if self._cross_lock is not None:
                stack.enter_context(self._cross_lock.acquire(exclusive=exclusive, cancel=cancel))
            stack.enter_context(self.memory_gate.slot(cancel=cancel))
            yield

    def wait_until_shared_ready(self, *, cancel: threading.Event | None = None) -> None:
        self._rwlock.wait_until_shared_ready(cancel=cancel)
        if self._cross_lock is not None:
            self._cross_lock.wait_until_shared_ready(cancel=cancel)
        self.memory_gate.wait_until_ready(cancel=cancel)

    @contextmanager
    def try_acquire_shared(self) -> Iterator[bool]:
        with ExitStack() as stack:
            if not stack.enter_context(self._rwlock.try_shared()):
                yield False
                return
            if self._cross_lock is not None and not stack.enter_context(
                self._cross_lock.try_shared()
            ):
                yield False
                return
            if not stack.enter_context(self.memory_gate.try_slot()):
                yield False
                return
            yield True

    def run_under_gpu_lock[ResultT](
        self,
        with_gpu_lock: Callable[[Callable[[], ResultT]], ResultT],
        invoke: Callable[[], ResultT],
        *,
        cancel: threading.Event | None = None,
    ) -> ResultT:
        """Hold neither gpu.lock while waiting on lane/memory nor lane/memory while waiting."""
        while True:
            self.wait_until_shared_ready(cancel=cancel)
            try:

                def inside_gpu() -> ResultT:
                    with self.try_acquire_shared() as acquired:
                        if not acquired:
                            raise _LaneBusyRetryError
                        return invoke()

                return with_gpu_lock(inside_gpu)
            except _LaneBusyRetryError:
                if cancel is not None:
                    cancel.wait(lane_locks.LANE_LOCK_POLL_SECONDS)
                else:
                    time.sleep(lane_locks.LANE_LOCK_POLL_SECONDS)


def active_coordinator() -> LaneCoordinator | None:
    return _COORDINATOR.get()


@contextmanager
def using_coordinator(coordinator: LaneCoordinator | None) -> Iterator[None]:
    token = _COORDINATOR.set(coordinator)
    try:
        yield
    finally:
        _COORDINATOR.reset(token)


def active_thread_limit() -> int | None:
    return _THREAD_LIMIT.get()


@contextmanager
def using_thread_limit(max_threads: int | None) -> Iterator[None]:
    token = _THREAD_LIMIT.set(max_threads)
    try:
        yield
    finally:
        _THREAD_LIMIT.reset(token)


def default_coordinator(gpu_lock: Path | None = None) -> LaneCoordinator:
    """Construct the live coordinator with cross-process exclusion even without GPU authority."""
    return LaneCoordinator(
        memory_gate=MemoryGate(reserve_bytes=memory_reserve_bytes()),
        lock_path=lane_locks.default_lanes_lock_path(gpu_lock),
    )


@contextmanager
def using_lane_controls(workers: int, *, gpu_lock: Path | None = None) -> Iterator[None]:
    """Bind coordinator and per-command thread bounds for a concurrent worker pool."""
    coordinator = active_coordinator() or default_coordinator(gpu_lock)
    thread_limit = active_thread_limit() or threads_per_command(workers)
    with using_coordinator(coordinator), using_thread_limit(thread_limit):
        yield


@contextmanager
def acquire_active(*, exclusive: bool, cancel: threading.Event | None = None) -> Iterator[None]:
    """Acquire the active lane coordinator slot, if any coordinator is bound."""
    coordinator = _COORDINATOR.get()
    if coordinator is None:
        yield
        return
    with coordinator.acquire(exclusive=exclusive, cancel=cancel):
        yield
