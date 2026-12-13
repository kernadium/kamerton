"""Fail-closed exclusive GPU lease acquisition and kernel-lock verification.

Protects machine-wide GPU telemetry and timing operations (``gpu_busy_percent``,
KFD client counts, device-wide DRM VRAM/GTT counters, thermal/power sensors,
hardware-limits acquisition, and standalone soak runs) from overlapping with shared
GPU slots or uncoordinated concurrent GPU callers.

Wire-compatible with the shared GPU authority lock protocol:
- Shared slots hold ``flock(LOCK_SH)`` on ``gpu.lock`` and ``flock(LOCK_EX)`` on
  ``gpu-slots/slot-<N>.lock``.
- Exclusive runs publish an atomic ``(pid, starttime)`` drain marker in
  ``gpu-priority/exclusive-<host>-<pid>-<token>.json`` while waiting for
  ``flock(LOCK_EX)`` on ``gpu.lock``, remove the marker once ``LOCK_EX`` is held,
  pass the lock descriptor to child processes via ``pass_fds``, and close it without
  calling ``LOCK_UN`` post-spawn so surviving descendants retain kernel exclusion.
- Every exclusive lease is backed by a positively device/inode-matched descriptor
  owned or inherited in ``/proc/self/fd`` and retained across the entire operation.
"""

from __future__ import annotations

import fcntl
import json
import os
import socket
import stat
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..jsonio import BenchmarkError
from .exclusive_gpu_proc import (
    fd_flock_modes,
    inherited_slot_holder,
    inspect_ancestor_lock_path,
    inspect_self_lock_path,
    names_same_file,
    proc_stat_summary,
    self_shared_lock_target,
)

GPU_AUTHORITY_ENV = "KAMERTON_GPU_AUTHORITY"
GPU_RUN_MODE_ENV = "KAMERTON_GPU_RUN_MODE"
GPU_SLOT_ENV = "KAMERTON_GPU_SLOT"
EXCLUSIVE_GPU_MODE = "exclusive"
SHARED_GPU_MODE = "shared"
EXCLUSIVE_GPU_ERROR_CODE = "BENCH_EXCLUSIVE_GPU_REQUIRED"
EXCLUSIVE_GPU_SCOPE = "machine_wide_gpu_requires_exclusive_access"
DEFAULT_GPU_LOCK_POLL_SECONDS = 0.05

_REPLACED_ATTEMPTS = 3
_SHARED_FILE_MODE = 0o666
_SHARED_DIR_MODE = 0o777
_DEAD_PROC_STATES = frozenset({b"Z", b"X", b"x"})


@dataclass(frozen=True, slots=True)
class ExclusiveGpuLease:
    """Active kernel-verified exclusive GPU lease backed by a self-held descriptor."""

    lock_path: Path
    descriptor: int
    inherited: bool
    waited_seconds: float


_ACTIVE_LEASE: ContextVar[ExclusiveGpuLease | None] = ContextVar(
    "kamerton_exclusive_gpu_lease", default=None
)
_HELD_EXCLUSIVE_GPU_FDS: ContextVar[tuple[int, ...]] = ContextVar(
    "kamerton_exclusive_gpu_fds", default=()
)
_STOP_REQUESTED: ContextVar[Callable[[], bool] | None] = ContextVar(
    "kamerton_exclusive_gpu_stop", default=None
)


def _gpu_lease_stop_requested() -> bool:
    predicate = _STOP_REQUESTED.get()
    return predicate is not None and predicate()


@contextmanager
def scoped_gpu_lease_stop(stop_requested: Callable[[], bool]) -> Iterator[None]:
    """Propagate an operator stop predicate into any nested exclusive GPU lease wait."""
    outer = _STOP_REQUESTED.get()
    combined = stop_requested if outer is None else (lambda: stop_requested() or outer())
    token = _STOP_REQUESTED.set(combined)
    try:
        yield
    finally:
        _STOP_REQUESTED.reset(token)


def _verified_exclusive_gpu_target(
    environ: Mapping[str, str] | None = None,
) -> tuple[Path, int] | None:
    env = os.environ if environ is None else environ
    active = _ACTIVE_LEASE.get()
    try:
        if environ is None and active is not None:
            require_exclusive_gpu_access("exclusive GPU child environment")
            return active.lock_path, active.descriptor
        configured = _resolve_configured_lock("exclusive GPU child environment", env, None)
        if configured is None:
            return None
        require_exclusive_gpu_access(
            "exclusive GPU child environment", environ=env, lock_path=configured
        )
    except BenchmarkError:
        return None
    self_state, self_fd = inspect_self_lock_path(configured)
    if self_state == "exclusive" and self_fd is not None:
        return configured, self_fd
    return None


def held_exclusive_gpu_descriptors() -> tuple[int, ...]:
    """Return kernel-locked GPU authority descriptors held by this process for child pass_fds."""
    held = list(_HELD_EXCLUSIVE_GPU_FDS.get())
    target = _verified_exclusive_gpu_target()
    if target is not None and target[1] not in held:
        held.append(target[1])
    return tuple(dict.fromkeys(held))


def exclusive_gpu_child_environment(*, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Return verified GPU authority env for child processes receiving held exclusive FDs."""
    target = _verified_exclusive_gpu_target(environ)
    if target is None:
        return {}
    return {GPU_AUTHORITY_ENV: str(target[0])}


def _fail(message: str) -> BenchmarkError:
    return BenchmarkError(EXCLUSIVE_GPU_ERROR_CODE, f"{EXCLUSIVE_GPU_ERROR_CODE}: {message}")


def _validate_lock_path(path: Path, operation: str) -> None:
    if not path.is_absolute():
        raise _fail(
            f"{operation} requires an absolute GPU authority lock path, not {os.fspath(path)!r}"
        )
    try:
        info = path.lstat()
    except OSError as error:
        raise _fail(
            f"{operation} requires an existing GPU authority lock file at {path} ({error})"
        ) from error
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise _fail(
            f"{operation} requires a non-symlink regular GPU authority lock file with link count 1 "
            f"at {path}"
        )


def _resolve_configured_lock(
    operation: str, env: Mapping[str, str], lock_path: Path | None
) -> Path | None:
    if lock_path is not None:
        _validate_lock_path(lock_path, operation)
        return lock_path
    raw_authority = env.get(GPU_AUTHORITY_ENV)
    if raw_authority is None:
        return None
    if not raw_authority:
        raise _fail(f"{operation} refused empty {GPU_AUTHORITY_ENV}; name an absolute lock file")
    candidate = Path(raw_authority)
    _validate_lock_path(candidate, operation)
    return candidate


def _write_drain_marker(lock_path: Path, operation: str) -> Path:
    priority_dir = lock_path.parent / "gpu-priority"
    host, pid = socket.gethostname(), os.getpid()
    observed = proc_stat_summary(pid)
    if observed is None or observed[0] in _DEAD_PROC_STATES:
        raise _fail(f"{operation} could not observe process starttime for exclusive drain marker")
    marker = priority_dir / f"exclusive-{host}-{pid}-{uuid.uuid4().hex[:8]}.json"
    temporary = priority_dir / f".{marker.name}.{pid}.{uuid.uuid4().hex[:8]}.tmp"
    payload = (
        json.dumps(
            {
                "host": host,
                "pid": pid,
                "starttime": observed[2],
                "started_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            },
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    try:
        priority_dir.mkdir(parents=True, exist_ok=True)
        with suppress(OSError):
            priority_dir.chmod(_SHARED_DIR_MODE)
        fd = os.open(
            temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, _SHARED_FILE_MODE
        )
        try:
            with suppress(OSError):
                os.fchmod(fd, _SHARED_FILE_MODE)
            os.write(fd, payload)
        finally:
            os.close(fd)
        temporary.replace(marker)
    except OSError as error:
        with suppress(OSError):
            temporary.unlink()
        raise _fail(
            f"{operation} could not write exclusive drain marker beside {lock_path}: {error}"
        ) from error
    return marker


def _remove_drain_marker(marker: Path | None) -> None:
    if marker is not None:
        with suppress(OSError):
            marker.unlink()


def _sleep_poll_interval(poll_seconds: float, deadline: float | None) -> None:
    remaining = poll_seconds
    while remaining > 0:
        if _gpu_lease_stop_requested():
            return
        if deadline is not None and time.monotonic() >= deadline:
            return
        step = min(remaining, DEFAULT_GPU_LOCK_POLL_SECONDS)
        time.sleep(step)
        remaining -= step


def _poll_exclusive_flock(
    descriptor: int,
    lock_path: Path,
    operation: str,
    *,
    poll_seconds: float,
    deadline: float | None,
) -> None:
    while True:
        if _gpu_lease_stop_requested():
            raise BenchmarkError(
                "BENCH_CANCELLED",
                f"{operation} cancelled while waiting for exclusive GPU lock {lock_path}",
            )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError as error:
            if _gpu_lease_stop_requested():
                raise BenchmarkError(
                    "BENCH_CANCELLED",
                    f"{operation} cancelled while waiting for exclusive GPU lock {lock_path}",
                ) from error
            if deadline is not None and time.monotonic() >= deadline:
                raise _fail(
                    f"{operation} timed out waiting for exclusive GPU lock {lock_path}"
                ) from error
            _sleep_poll_interval(poll_seconds, deadline)


def _acquire_exclusive_descriptor(
    lock_path: Path,
    operation: str,
    *,
    poll_seconds: float,
    timeout_seconds: float | None,
) -> tuple[int, float]:
    if poll_seconds <= 0:
        raise _fail(f"{operation} requires a positive GPU lock poll interval")
    if timeout_seconds is not None and timeout_seconds < 0:
        raise _fail(f"{operation} requires a non-negative GPU lock timeout")
    if _gpu_lease_stop_requested():
        raise BenchmarkError(
            "BENCH_CANCELLED",
            f"{operation} cancelled before waiting for exclusive GPU lock {lock_path}",
        )
    started = time.monotonic()
    deadline = None if timeout_seconds is None else started + timeout_seconds
    marker: Path | None = _write_drain_marker(lock_path, operation)
    try:
        for _attempt in range(_REPLACED_ATTEMPTS):
            try:
                descriptor = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
            except OSError as error:
                raise _fail(f"{operation} cannot open GPU lock {lock_path}: {error}") from error
            try:
                meta = os.fstat(descriptor)
                if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                    raise _fail(f"{operation} refused invalid GPU lock file {lock_path}")
                _poll_exclusive_flock(
                    descriptor, lock_path, operation, poll_seconds=poll_seconds, deadline=deadline
                )
                if _gpu_lease_stop_requested():
                    raise BenchmarkError(
                        "BENCH_CANCELLED",
                        f"{operation} cancelled while acquiring exclusive GPU lock {lock_path}",
                    )
                if names_same_file(descriptor, lock_path):
                    _remove_drain_marker(marker)
                    marker = None
                    return descriptor, time.monotonic() - started
            except BaseException:
                os.close(descriptor)
                raise
            os.close(descriptor)
        raise _fail(
            f"{operation} refused GPU lock {lock_path}: replaced {_REPLACED_ATTEMPTS} times"
        )
    finally:
        _remove_drain_marker(marker)


def _dup_inherited_exclusive_descriptor(inherited_fd: int, lock_path: Path, operation: str) -> int:
    try:
        held_fd = fcntl.fcntl(inherited_fd, fcntl.F_DUPFD_CLOEXEC, 0)
    except OSError as error:
        raise _fail(
            f"{operation} could not retain inherited exclusive GPU lock on {lock_path}: {error}"
        ) from error
    if not names_same_file(held_fd, lock_path) or (
        "WRITE" not in fd_flock_modes(os.getpid(), str(held_fd))
    ):
        os.close(held_fd)
        raise _fail(
            f"{operation} inherited descriptor on {lock_path} no longer holds an exclusive flock"
        )
    return held_fd


def _check_env_and_shared_locks(
    operation: str, env: Mapping[str, str], lock_path: Path | None
) -> str | None:
    raw_mode = env.get(GPU_RUN_MODE_ENV)
    raw_slot = env.get(GPU_SLOT_ENV)
    if raw_mode not in (None, "", EXCLUSIVE_GPU_MODE):
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"(refused under {GPU_RUN_MODE_ENV}={raw_mode!r}); run under an exclusive GPU lock"
        )
    if raw_slot not in (None, ""):
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"(refused with active {GPU_SLOT_ENV}={raw_slot!r}); run under an exclusive GPU lock"
        )
    slot_holder = inherited_slot_holder(lock_path)
    if slot_holder is not None:
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"(refused inherited shared GPU slot lock held by pid {slot_holder})"
        )
    shared_target = self_shared_lock_target()
    if shared_target is not None:
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"(refused shared flock on {shared_target})"
        )
    return raw_mode


def _active_lease_is_valid(lease: ExclusiveGpuLease) -> bool:
    return names_same_file(lease.descriptor, lease.lock_path) and (
        "WRITE" in fd_flock_modes(os.getpid(), str(lease.descriptor))
    )


def _missing_self_lock_detail(configured: Path, self_state: str) -> str:
    if self_state != "none":
        return f"this process holds {configured} in {self_state} mode"
    ancestor_state, ancestor_pid = inspect_ancestor_lock_path(configured)
    if ancestor_state != "none" and ancestor_pid is not None:
        return (
            f"ancestor pid {ancestor_pid} holds {configured} in {ancestor_state} mode "
            "without passing the descriptor to this process"
        )
    return f"this process holds no exclusive flock descriptor on {configured}"


def _verify_configured_lock_access(operation: str, configured: Path) -> None:
    if inherited_slot_holder(configured) is not None:
        raise _fail(f"{operation} refused inherited shared GPU slot beside {configured}")
    self_state, _self_fd = inspect_self_lock_path(configured)
    if self_state != "exclusive":
        detail = _missing_self_lock_detail(configured, self_state)
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"({detail}); acquire or inherit an exclusive GPU lock descriptor"
        )


def _refuse_unconfigured_lock(operation: str, raw_mode: str | None) -> None:
    if raw_mode == EXCLUSIVE_GPU_MODE:
        raise _fail(
            f"{operation} reads machine-wide GPU state and requires exclusive GPU access "
            f"(refused unverifiable {GPU_RUN_MODE_ENV}={raw_mode!r} without a configured and "
            f"matched GPU authority lock descriptor; pass --gpu-lock PATH or set "
            f"{GPU_AUTHORITY_ENV})"
        )
    raise _fail(
        f"{operation} reads machine-wide GPU state and requires exclusive GPU access; "
        f"acquire an exclusive GPU lease, pass --gpu-lock PATH, or set {GPU_AUTHORITY_ENV} "
        "with a matched inherited exclusive lock descriptor"
    )


def require_exclusive_gpu_access(
    operation: str,
    *,
    environ: Mapping[str, str] | None = None,
    lock_path: Path | None = None,
) -> None:
    """Verify a positively matched exclusive GPU kernel lease; fail closed on any gap.

    Requires either a live active ``exclusive_gpu_lease`` in this context or a configured
    authority lock path (``lock_path`` / ``KAMERTON_GPU_AUTHORITY``) positively matched by
    ``(st_dev, st_ino)`` to a ``flock(LOCK_EX)`` descriptor in ``/proc/self/fd``.
    Refuses unset environment with no active lease, ``shared`` mode, active
    ``KAMERTON_GPU_SLOT``, unknown mode values, inherited ``gpu-slots/slot-*.lock`` or
    ``LOCK_SH`` descriptors, parent-only (``FD_CLOEXEC``) locks, and unrelated write locks.
    """
    env = os.environ if environ is None else environ
    active = _ACTIVE_LEASE.get()
    active_path = None if active is None else active.lock_path
    raw_mode = _check_env_and_shared_locks(operation, env, lock_path or active_path)
    if environ is None and lock_path is None and active is not None:
        if _active_lease_is_valid(active):
            return
        raise _fail(f"{operation} lost its verified exclusive GPU kernel lock")
    configured = _resolve_configured_lock(operation, env, lock_path)
    if configured is not None:
        _verify_configured_lock_access(operation, configured)
        return
    _refuse_unconfigured_lock(operation, raw_mode)


def has_exclusive_gpu_lease(
    *,
    environ: Mapping[str, str] | None = None,
    lock_path: Path | None = None,
) -> bool:
    """Return whether this context currently holds a verified exclusive GPU kernel lease."""
    try:
        require_exclusive_gpu_access(
            "exclusive GPU lease probe", environ=environ, lock_path=lock_path
        )
    except BenchmarkError:
        return False
    return True


@contextmanager
def _bind_lease(lease: ExclusiveGpuLease) -> Iterator[ExclusiveGpuLease]:
    lease_token = _ACTIVE_LEASE.set(lease)
    fd_token = _HELD_EXCLUSIVE_GPU_FDS.set((*_HELD_EXCLUSIVE_GPU_FDS.get(), lease.descriptor))
    try:
        yield lease
    finally:
        _HELD_EXCLUSIVE_GPU_FDS.reset(fd_token)
        _ACTIVE_LEASE.reset(lease_token)
        # Never call LOCK_UN post-spawn: surviving child processes retain the inherited flock.
        os.close(lease.descriptor)


def _retain_or_refuse_existing_lock(
    operation: str, configured: Path, raw_mode: str | None
) -> ExclusiveGpuLease | None:
    if inherited_slot_holder(configured) is not None:
        raise _fail(f"{operation} refused inherited shared GPU slot beside {configured}")
    self_state, self_fd = inspect_self_lock_path(configured)
    if self_state == "exclusive" and self_fd is not None:
        held_fd = _dup_inherited_exclusive_descriptor(self_fd, configured, operation)
        return ExclusiveGpuLease(configured, held_fd, True, 0.0)
    if self_state in {"shared", "unlocked"}:
        raise _fail(
            f"{operation} requires exclusive GPU access (this process holds {configured} "
            f"in {self_state} mode; refusing to deadlock or overlap)"
        )
    ancestor_state, ancestor_pid = inspect_ancestor_lock_path(configured)
    if ancestor_state != "none" and ancestor_pid is not None:
        raise _fail(
            f"{operation} requires an owned or inherited exclusive GPU lock descriptor "
            f"(ancestor pid {ancestor_pid} holds {configured} in {ancestor_state} mode "
            "without passing the descriptor to this process; refusing unverifiable parent-only "
            "ownership)"
        )
    if raw_mode == EXCLUSIVE_GPU_MODE:
        raise _fail(
            f"{operation} requires exclusive GPU access (refused unbacked "
            f"{GPU_RUN_MODE_ENV}={raw_mode!r} without an exclusive descriptor on {configured})"
        )
    return None


@contextmanager
def exclusive_gpu_lease(
    operation: str,
    *,
    lock_path: Path | None = None,
    environ: Mapping[str, str] | None = None,
    poll_seconds: float = DEFAULT_GPU_LOCK_POLL_SECONDS,
    timeout_seconds: float | None = None,
) -> Iterator[ExclusiveGpuLease]:
    """Retain a matched inherited exclusive descriptor or acquire one with drain signaling."""
    if _gpu_lease_stop_requested():
        raise BenchmarkError(
            "BENCH_CANCELLED", f"{operation} cancelled before acquiring exclusive GPU lock"
        )
    env = os.environ if environ is None else environ
    raw_mode = _check_env_and_shared_locks(operation, env, lock_path)
    configured = _resolve_configured_lock(operation, env, lock_path)
    if configured is None:
        _refuse_unconfigured_lock(operation, raw_mode)
        raise _fail(f"{operation} requires a configured GPU authority lock file")
    retained = _retain_or_refuse_existing_lock(operation, configured, raw_mode)
    if retained is not None:
        with _bind_lease(retained) as lease:
            yield lease
        return
    descriptor, waited = _acquire_exclusive_descriptor(
        configured, operation, poll_seconds=poll_seconds, timeout_seconds=timeout_seconds
    )
    with _bind_lease(ExclusiveGpuLease(configured, descriptor, False, waited)) as lease:
        yield lease
