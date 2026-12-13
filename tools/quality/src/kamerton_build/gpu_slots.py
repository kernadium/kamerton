"""Machine-wide kernel-locked GPU slot counter and exclusive drain protocol.

- max_slots == 1 (default): exclusive flock(LOCK_EX) on gpu.lock.
- max_slots > 1, non-timing: flock(LOCK_SH) on gpu.lock plus flock(LOCK_EX) on
  gpu-slots/slot-<i>.lock, admitted one start at a time under gpu-slots/admission.lock
  when no live exclusive drain marker exists and the free-memory floor holds.
- Exclusive / timing / solo-rerun runs publish a (pid, starttime)-checked drain marker in
  gpu-priority/exclusive-<host>-<pid>-<token>.json while waiting so active shared slots
  drain and no new shared GPU work starts until the exclusive run finishes.

Descriptors passed to children are never unlocked with LOCK_UN post-spawn: parent exit or
SIGKILL closes only the parent's copy, so the kernel retains the lock until all descendants exit.
"""

from __future__ import annotations

import fcntl
import importlib
import json
import os
import re
import socket
import stat
import time
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import process_environment
from .registry import BuildError

MAX_SLOTS_SWITCH = "KAMERTON_GPU_MAX_SLOTS"
DEFAULT_MAX_SLOTS = 1
DEFAULT_FRESH_SECONDS = 30.0
STALE_MARKER_SECONDS = 600.0
MEMORY_RESERVE_SWITCH = "KAMERTON_MEMORY_RESERVE_MIB"
DEFAULT_MEMORY_RESERVE_MIB = 16 * 1024
EXCLUSIVE_ONLY_SWITCH = "KAMERTON_GPU_EXCLUSIVE_ONLY"

_SLOT_RE = re.compile(r"slot-(\d+)\.lock")
_TIMING_TOKEN_RE = re.compile(
    r"(?:^|[/\s_-])(?:kamerton_benchmark(?:\.\S+|\b)|roof_probe\b|hardware_limits\b"
    r"|soak(?:\b|[._-]))"
)
_DEAD_PROC_STATES = frozenset({b"Z", b"X", b"x"})
_PROC_STARTTIME_INDEX = 19
_MEMINFO_MIN_FIELDS = 2
_RECORD_BYTES = 8192
_SHARED_FILE_MODE = 0o666
_SHARED_DIR_MODE = 0o777
_MIB = 1024 * 1024
_KIB = 1024
_ACTIVE_MAX_SLOTS: ContextVar[int | None] = ContextVar("kamerton_gpu_max_slots", default=None)


@dataclass(frozen=True, slots=True)
class SlotClaim:
    """Kernel-locked descriptors acquired for one shared GPU slot."""

    gpu_fd: int
    slot_fd: int
    slot: int


@dataclass(frozen=True, slots=True)
class SharedAdmissionConfig:
    """Parameters governing one serialized shared-slot admission attempt."""

    max_slots: int
    read_available: Callable[[], int]
    reserve_bytes: Callable[[], int]
    fresh_seconds: float = DEFAULT_FRESH_SECONDS
    device_id: str | None = None
    may_attempt: Callable[[], bool] | None = None


def active_max_slots() -> int | None:
    """Return the bound in-process GPU slot cap for the current run, if any."""
    return _ACTIVE_MAX_SLOTS.get()


@contextmanager
def using_max_slots(max_slots: int | None) -> Iterator[None]:
    """Bind the active GPU slot cap so parallel family dispatch mirrors the GPU authority."""
    token = _ACTIVE_MAX_SLOTS.set(max_slots)
    try:
        yield
    finally:
        _ACTIVE_MAX_SLOTS.reset(token)


def parse_max_slots(environ: Mapping[str, str] | None = None) -> int:
    """Parse KAMERTON_GPU_MAX_SLOTS (default 1); fail closed on invalid values."""
    raw = (os.environ if environ is None else environ).get(MAX_SLOTS_SWITCH)
    if raw is None:
        return DEFAULT_MAX_SLOTS
    if re.fullmatch(r"[1-9][0-9]*", raw) is None:
        raise BuildError(f"{MAX_SLOTS_SWITCH} must be a positive whole number; found {raw!r}.", 2)
    return int(raw)


def slot_directories(lock_path: Path, device_id: str | None = None) -> tuple[Path, Path]:
    """Return (gpu-slots, gpu-priority) directories for a lock file (or per-GPU subdir)."""
    root = lock_path.parent if device_id is None else lock_path.parent / f"gpu-{device_id}"
    return root / "gpu-slots", root / "gpu-priority"


def _ensure_shared_dir(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with suppress(OSError):
        directory.chmod(_SHARED_DIR_MODE)


def _open_shared_file(path: Path) -> int:
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, _SHARED_FILE_MODE)
    with suppress(OSError):
        os.fchmod(fd, _SHARED_FILE_MODE)
    return fd


def _try_flock(descriptor: int, operation: int) -> bool:
    try:
        fcntl.flock(descriptor, operation | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _write_atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_CLOEXEC, _SHARED_FILE_MODE)
    try:
        try:
            with suppress(OSError):
                os.fchmod(fd, _SHARED_FILE_MODE)
            os.write(fd, (json.dumps(dict(payload), sort_keys=True) + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        temporary.replace(path)
    except BaseException:
        _unlink_quietly(temporary)
        raise


def _read_regular_bytes(path: Path) -> tuple[bytes, float] | None:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        meta = os.fstat(fd)
        return (os.read(fd, _RECORD_BYTES), meta.st_mtime) if stat.S_ISREG(meta.st_mode) else None
    except OSError:
        return None
    finally:
        os.close(fd)


def names_same_file(descriptor: int, path: Path) -> bool:
    """Whether path still names the exact regular file inode held by descriptor."""
    try:
        named = path.lstat()
    except OSError:
        return False
    held = os.fstat(descriptor)
    return (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino) and held.st_nlink == 1


def process_starttime(pid: int) -> int | None:
    """Live process starttime ticks from /proc/<pid>/stat, or None when gone/zombie/dead."""
    if pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
        close_paren = raw.rfind(b")")
        fields = raw[close_paren + 2 :].split() if close_paren >= 0 else []
        if len(fields) <= _PROC_STARTTIME_INDEX or fields[0] in _DEAD_PROC_STATES:
            return None
        return int(fields[_PROC_STARTTIME_INDEX])
    except (OSError, ValueError):
        return None


def memory_reserve_bytes() -> int:
    """Required MemAvailable reserve in bytes (default 16 GiB via KAMERTON_MEMORY_RESERVE_MIB)."""
    raw = os.environ.get(MEMORY_RESERVE_SWITCH)
    if raw is None:
        return DEFAULT_MEMORY_RESERVE_MIB * _MIB
    if re.fullmatch(r"[1-9][0-9]*", raw) is None:
        raise BuildError(
            f"{MEMORY_RESERVE_SWITCH} must be a positive whole number of MiB; found {raw!r}.", 2
        )
    return int(raw) * _MIB


def read_mem_available_bytes() -> int:
    """Read host/cgroup-bounded MemAvailable bytes; prefers machine_concurrency when available."""
    try:
        concurrency = importlib.import_module("kamerton_quality.machine_concurrency")
    except ModuleNotFoundError:
        concurrency = None
    if concurrency is not None:
        return int(concurrency.read_mem_available_bytes())
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= _MEMINFO_MIN_FIELDS and parts[1].isdigit():
                return int(parts[1]) * _KIB
    raise BuildError("MemAvailable is missing from /proc/meminfo.", 3)


def is_gpu_timing_command(component: str, gate: str, argv: Sequence[str]) -> bool:
    """Whether a GPU command measures time and must run exclusively with drain."""
    if os.environ.get(EXCLUSIVE_ONLY_SWITCH) == "1" or (
        component == "hardware_limits_native" and gate == "test"
    ):
        return True
    command = process_environment.parse_env_prefix(argv).command
    for index, token in enumerate(command):
        if token == "-m" and index + 1 < len(command):
            expr = command[index + 1]
            if not re.search(r"\bnot\s+timing\b", expr) and re.search(r"\btiming\b", expr):
                return True
        if _TIMING_TOKEN_RE.search(token):
            return True
        if Path(token).name == "kamerton":
            for following in command[index + 1 :]:
                if following == "--":
                    break
                if following == "bench":
                    return True
    return False


def write_exclusive_marker(priority_dir: Path) -> Path:
    """Atomically publish a (pid, starttime)-backed exclusive drain marker."""
    _ensure_shared_dir(priority_dir)
    host, pid = socket.gethostname(), os.getpid()
    starttime = process_starttime(pid)
    if starttime is None:
        raise BuildError(f"Could not read /proc/{pid}/stat starttime for drain marker.", 3)
    marker = priority_dir / f"exclusive-{host}-{pid}-{uuid.uuid4().hex[:8]}.json"
    utc = datetime.now(UTC).isoformat(timespec="seconds")
    _write_atomic_json(
        marker, {"host": host, "pid": pid, "starttime": starttime, "started_utc": utc}
    )
    return marker


def remove_exclusive_marker(marker: Path | None) -> None:
    """Best-effort removal of a process's exclusive drain marker."""
    if marker is not None:
        _unlink_quietly(marker)


def _parse_marker_payload(raw: bytes) -> dict[str, Any] | None:
    if not raw.strip():
        return None
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(parsed, dict):
        return None
    pid, starttime, host = parsed.get("pid"), parsed.get("starttime"), parsed.get("host")
    valid = type(pid) is int and type(starttime) is int and isinstance(host, str) and bool(host)
    return parsed if valid else None


def _unlink_quietly(path: Path) -> None:
    with suppress(OSError):
        path.unlink()


def live_exclusive_markers(
    priority_dir: Path, *, fresh_seconds: float = DEFAULT_FRESH_SECONDS
) -> list[dict[str, Any]]:
    """Return live exclusive drain markers and reap dead local (pid, starttime) markers."""
    if not priority_dir.is_dir():
        return []
    local_host, now, live = socket.gethostname(), time.time(), []
    for entry in sorted(priority_dir.glob("exclusive-*")):
        loaded = _read_regular_bytes(entry)
        if loaded is None:
            continue
        raw, mtime = loaded
        payload = _parse_marker_payload(raw)
        if payload is not None:
            if (
                payload["host"] != local_host
                or process_starttime(payload["pid"]) == payload["starttime"]
            ):
                live.append(payload)
            else:
                _unlink_quietly(entry)
        elif mtime >= now - fresh_seconds:
            live.append({"marker": entry.name, "unparsed_mtime": mtime})
        elif mtime < now - STALE_MARKER_SECONDS:
            _unlink_quietly(entry)
    return live


def has_live_exclusive_marker(
    priority_dir: Path, *, fresh_seconds: float = DEFAULT_FRESH_SECONDS
) -> bool:
    """Whether any live exclusive waiter is draining shared GPU work."""
    return bool(live_exclusive_markers(priority_dir, fresh_seconds=fresh_seconds))


def _slot_numbers(slots_dir: Path, max_slots: int) -> list[int]:
    discovered = {
        int(match.group(1))
        for entry in slots_dir.glob("slot-*.lock")
        if (match := _SLOT_RE.fullmatch(entry.name)) is not None
    }
    return sorted(set(range(1, max_slots + 1)) | discovered)


def _scan_slots(slots_dir: Path, max_slots: int) -> tuple[int | None, list[int]]:
    free_slot: int | None = None
    active: list[int] = []
    for number in _slot_numbers(slots_dir, max_slots):
        probe = _open_shared_file(slots_dir / f"slot-{number}.lock")
        try:
            if _try_flock(probe, fcntl.LOCK_EX):
                for suffix in ("meta", "overlapped"):
                    _unlink_quietly(slots_dir / f"slot-{number}.{suffix}")
                if 1 <= number <= max_slots and free_slot is None:
                    free_slot = number
            else:
                active.append(number)
        finally:
            os.close(probe)
    return free_slot, active


def _probe_locked_slot(lock_file: Path) -> bool:
    if not lock_file.is_file():
        return False
    try:
        probe = os.open(lock_file, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        return False
    try:
        return not _try_flock(probe, fcntl.LOCK_EX)
    finally:
        os.close(probe)


def _has_other_active_slot(slots_dir: Path, own_slot: int) -> bool:
    return any(
        number != own_slot and _probe_locked_slot(slots_dir / f"slot-{number}.lock")
        for number in _slot_numbers(slots_dir, own_slot)
    )


@contextmanager
def _admission_locked(slots_dir: Path) -> Iterator[None]:
    _ensure_shared_dir(slots_dir)
    admission_fd = _open_shared_file(slots_dir / "admission.lock")
    try:
        fcntl.flock(admission_fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(admission_fd)


def _claim_slot_after_gpu_lock(
    slots_dir: Path,
    gpu_fd: int,
    config: SharedAdmissionConfig,
    metadata: Mapping[str, Any],
) -> tuple[SlotClaim | None, str | None]:
    free_slot, active_slots = _scan_slots(slots_dir, config.max_slots)
    if len(active_slots) >= config.max_slots or free_slot is None:
        return None, "slots_full"
    if config.read_available() < config.reserve_bytes():
        return None, "memory_floor"
    slot_fd = _open_shared_file(slots_dir / f"slot-{free_slot}.lock")
    meta_path = slots_dir / f"slot-{free_slot}.meta"
    meta_written = False
    try:
        if not _try_flock(slot_fd, fcntl.LOCK_EX):
            os.close(slot_fd)
            return None, "slot_busy"
        if config.may_attempt is not None and not config.may_attempt():
            os.close(slot_fd)
            return None, "turn_lost"
        utc = datetime.now(UTC).isoformat(timespec="seconds")
        payload = {
            **metadata,
            "mode": "shared",
            "slot": free_slot,
            "started_utc": utc,
            "admitted_epoch": time.time(),
        }
        _write_atomic_json(meta_path, payload)
        meta_written = True
        with suppress(FileNotFoundError):
            (slots_dir / f"slot-{free_slot}.overlapped").unlink()
        for target in (free_slot, *active_slots) if active_slots else ():
            os.close(_open_shared_file(slots_dir / f"slot-{target}.overlapped"))
        return SlotClaim(gpu_fd=gpu_fd, slot_fd=slot_fd, slot=free_slot), None
    except BaseException:
        if meta_written:
            _unlink_quietly(meta_path)
        os.close(slot_fd)
        raise


def try_claim_shared_slot(
    lock_path: Path,
    config: SharedAdmissionConfig,
    metadata: Mapping[str, Any],
) -> tuple[SlotClaim | None, str | None]:
    """Perform one serialized shared-slot admission check under gpu-slots/admission.lock."""
    slots_dir, priority_dir = slot_directories(lock_path, config.device_id)
    with _admission_locked(slots_dir):
        if has_live_exclusive_marker(priority_dir, fresh_seconds=config.fresh_seconds):
            return None, "exclusive_drain"
        try:
            gpu_fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None, "missing_lock"
        claim: SlotClaim | None = None
        try:
            if not _try_flock(gpu_fd, fcntl.LOCK_SH):
                return None, "exclusive_held"
            if not names_same_file(gpu_fd, lock_path):
                return None, "replaced"
            claim, reason = _claim_slot_after_gpu_lock(slots_dir, gpu_fd, config, metadata)
            return claim, reason
        finally:
            if claim is None:
                os.close(gpu_fd)


def release_shared_slot(lock_path: Path, claim: SlotClaim, *, device_id: str | None = None) -> bool:
    """Release parent descriptors (NEVER LOCK_UN) and return whether whole-run overlap occurred."""
    slots_dir, _priority_dir = slot_directories(lock_path, device_id)
    pending_fds = [claim.slot_fd, claim.gpu_fd]
    try:
        with _admission_locked(slots_dir):
            overlapped_path = slots_dir / f"slot-{claim.slot}.overlapped"
            overlapped = overlapped_path.exists() or _has_other_active_slot(slots_dir, claim.slot)
            # Never call LOCK_UN post-spawn: surviving descendants retain kernel locks via open fds.
            os.close(pending_fds.pop(0))
            probe = _open_shared_file(slots_dir / f"slot-{claim.slot}.lock")
            try:
                if _try_flock(probe, fcntl.LOCK_EX):
                    for path in (slots_dir / f"slot-{claim.slot}.meta", overlapped_path):
                        _unlink_quietly(path)
            finally:
                os.close(probe)
            os.close(pending_fds.pop(0))
            return overlapped
    finally:
        for fd in pending_fds:
            with suppress(OSError):
                os.close(fd)


def lock_hold_mode(lock_path: Path) -> str:
    """Return 'free', 'shared', or 'exclusive' via non-blocking flock probes without retaining."""
    try:
        fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    except OSError:
        return "free"
    try:
        if _try_flock(fd, fcntl.LOCK_EX):
            return "free"
        return "shared" if _try_flock(fd, fcntl.LOCK_SH) else "exclusive"
    finally:
        os.close(fd)


def _read_slot_meta(path: Path) -> dict[str, Any] | None:
    loaded = _read_regular_bytes(path)
    if loaded is None:
        return None
    with suppress(UnicodeDecodeError, ValueError):
        parsed = json.loads(loaded[0].decode("utf-8"))
        return parsed if isinstance(parsed, dict) else None
    return None


def active_slot_status(
    lock_path: Path,
    *,
    max_slots: int,
    fresh_seconds: float = DEFAULT_FRESH_SECONDS,
    device_id: str | None = None,
) -> dict[str, Any]:
    """Inspect active shared slots, lock mode, and live exclusive drain waiters."""
    slots_dir, priority_dir = slot_directories(lock_path, device_id)
    active_slots = [
        {
            "slot": number,
            "meta": _read_slot_meta(slots_dir / f"slot-{number}.meta"),
            "overlapped": (slots_dir / f"slot-{number}.overlapped").exists(),
        }
        for number in (_slot_numbers(slots_dir, max_slots) if slots_dir.is_dir() else ())
        if _probe_locked_slot(slots_dir / f"slot-{number}.lock")
    ]
    return {
        "max_slots": max_slots,
        "mode": lock_hold_mode(lock_path),
        "active_slots": active_slots,
        "exclusive_waiters": live_exclusive_markers(priority_dir, fresh_seconds=fresh_seconds),
    }


def has_inherited_slot_lock(lock_path: Path, *, device_id: str | None = None) -> int | None:
    """Return this process or nearest ancestor holding any gpu-slots/slot-*.lock, if any."""
    slots_dir, _ = slot_directories(lock_path, device_id)
    if not slots_dir.is_dir():
        return None
    inodes: set[tuple[int, int]] = set()
    for entry in slots_dir.glob("slot-*.lock"):
        with suppress(OSError):
            info = entry.stat()
            inodes.add((info.st_dev, info.st_ino))
    pid = os.getpid() if inodes else 0
    while pid > 1:
        with suppress(OSError), os.scandir(f"/proc/{pid}/fd") as descriptors:
            for descriptor in descriptors:
                with suppress(OSError):
                    held = Path(descriptor.path).stat()
                    if stat.S_ISREG(held.st_mode) and (held.st_dev, held.st_ino) in inodes:
                        return pid
        try:
            raw = Path(f"/proc/{pid}/stat").read_bytes()
            pid = int(raw[raw.rfind(b")") + 2 :].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return None


def try_claim_exclusive_lock(
    lock_path: Path,
    config: SharedAdmissionConfig,
    *,
    serialize_admission: bool = True,
) -> tuple[int | None, str | None]:
    """Perform one memory-floor-checked exclusive admission attempt (serialized with slots)."""
    slots_dir, _ = slot_directories(lock_path, config.device_id)
    with _admission_locked(slots_dir) if serialize_admission else nullcontext():
        if config.read_available() < config.reserve_bytes():
            return None, "memory_floor"
        try:
            gpu_fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
        except FileNotFoundError:
            return None, "missing_lock"
        claimed = False
        try:
            meta = os.fstat(gpu_fd)
            if not stat.S_ISREG(meta.st_mode) or meta.st_nlink != 1:
                raise BuildError(f"GPU authority {lock_path}: invalid lock file or link count.", 3)
            if not _try_flock(gpu_fd, fcntl.LOCK_EX):
                return None, "locked"
            if not names_same_file(gpu_fd, lock_path):
                return None, "replaced"
            if config.may_attempt is not None and not config.may_attempt():
                return None, "turn_lost"
            claimed = True
            return gpu_fd, None
        finally:
            if not claimed:
                os.close(gpu_fd)


def should_rerun_solo(
    mode: str, *, overlapped: bool, observed_exit: int, cancelled: bool = False
) -> bool:
    """Whether a failing shared GPU command qualifies for one exclusive solo rerun."""
    return mode == "shared" and overlapped and observed_exit != 0 and not cancelled
