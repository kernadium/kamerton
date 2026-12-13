"""Linux procfs inspection helpers for kernel-held exclusive and shared GPU locks."""

from __future__ import annotations

import os
import re
import stat
from contextlib import suppress
from pathlib import Path

_PROC_STATE_INDEX = 0
_PROC_PPID_INDEX = 1
_PROC_STARTTIME_INDEX = 19
_FLOCK_MIN_FIELDS = 4
_SLOT_LOCK_RE = re.compile(r"slot-\d+\.lock")


def proc_stat_summary(pid: int) -> tuple[bytes, int, int] | None:
    """Return (state, ppid, starttime) from /proc/<pid>/stat using raw bytes."""
    try:
        raw = Path(f"/proc/{pid}/stat").read_bytes()
    except OSError:
        return None
    close = raw.rfind(b")")
    if close < 0 or raw[close + 1 : close + 2] != b" ":
        return None
    fields = raw[close + 2 :].split()
    if len(fields) <= _PROC_STARTTIME_INDEX:
        return None
    try:
        return (
            fields[_PROC_STATE_INDEX],
            int(fields[_PROC_PPID_INDEX]),
            int(fields[_PROC_STARTTIME_INDEX]),
        )
    except ValueError:
        return None


def process_chain() -> tuple[int, ...]:
    """Return this process PID followed by its live ancestor PIDs."""
    chain: list[int] = []
    seen: set[int] = set()
    pid = os.getpid()
    while pid > 1 and pid not in seen:
        chain.append(pid)
        seen.add(pid)
        observed = proc_stat_summary(pid)
        if observed is None:
            break
        pid = observed[1]
    return tuple(chain)


def fd_flock_modes(pid: int, fd_name: str) -> frozenset[str]:
    """Return kernel FLOCK modes ('WRITE' / 'READ') reported by /proc/<pid>/fdinfo/<fd>."""
    try:
        text = Path(f"/proc/{pid}/fdinfo/{fd_name}").read_text(encoding="ascii", errors="replace")
    except OSError:
        return frozenset()
    modes: set[str] = set()
    for line in text.splitlines():
        if not line.startswith("lock:"):
            continue
        parts = line.partition(":")[2].split()
        if len(parts) >= _FLOCK_MIN_FIELDS and parts[1] == "FLOCK":
            modes.add(parts[3])
    return frozenset(modes)


def _is_slot_lock_path(target: str) -> bool:
    candidate = Path(target)
    return candidate.parent.name == "gpu-slots" and bool(_SLOT_LOCK_RE.fullmatch(candidate.name))


def _slot_lock_inodes(lock_path: Path | None) -> set[tuple[int, int]]:
    if lock_path is None:
        return set()
    slots_dir = lock_path.parent / "gpu-slots"
    if not slots_dir.is_dir():
        return set()
    inodes: set[tuple[int, int]] = set()
    for entry in slots_dir.glob("slot-*.lock"):
        with suppress(OSError):
            info = entry.lstat()
            if stat.S_ISREG(info.st_mode):
                inodes.add((info.st_dev, info.st_ino))
    return inodes


def _entry_matches_slot_lock(entry: os.DirEntry[str], slot_inodes: set[tuple[int, int]]) -> bool:
    entry_path = Path(entry.path)
    try:
        target = str(entry_path.readlink())
    except OSError:
        return False
    if _is_slot_lock_path(target):
        return True
    if not slot_inodes:
        return False
    try:
        info = entry_path.stat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and (info.st_dev, info.st_ino) in slot_inodes


def inherited_slot_holder(lock_path: Path | None) -> int | None:
    """Return this PID or nearest ancestor holding any gpu-slots/slot-*.lock descriptor."""
    slot_inodes = _slot_lock_inodes(lock_path)
    for pid in process_chain():
        try:
            with os.scandir(f"/proc/{pid}/fd") as entries:
                for entry in entries:
                    if _entry_matches_slot_lock(entry, slot_inodes):
                        return pid
        except OSError:
            continue
    return None


def self_shared_lock_target() -> str | None:
    """Return any .lock file path currently held with flock(LOCK_SH) by this process."""
    self_pid = os.getpid()
    try:
        with os.scandir(f"/proc/{self_pid}/fd") as entries:
            for entry in entries:
                if "READ" not in fd_flock_modes(self_pid, entry.name):
                    continue
                with suppress(OSError):
                    target = Path(entry.path).readlink()
                    if target.suffix == ".lock":
                        return str(target)
    except OSError:
        return None
    return None


def _regular_inode_key(lock_path: Path) -> tuple[int, int] | None:
    try:
        named = lock_path.lstat()
    except OSError:
        return None
    if not stat.S_ISREG(named.st_mode) or named.st_nlink != 1:
        return None
    return named.st_dev, named.st_ino


def _pid_inode_lock_state(pid: int, inode_key: tuple[int, int]) -> tuple[str, int | None]:
    best_state = "none"
    best_fd: int | None = None
    try:
        with os.scandir(f"/proc/{pid}/fd") as entries:
            for entry in entries:
                if not entry.name.isdecimal():
                    continue
                try:
                    info = Path(entry.path).stat()
                except OSError:
                    continue
                if not stat.S_ISREG(info.st_mode) or (info.st_dev, info.st_ino) != inode_key:
                    continue
                fd_num = int(entry.name)
                modes = fd_flock_modes(pid, entry.name)
                if "WRITE" in modes:
                    return "exclusive", fd_num
                if "READ" in modes:
                    best_state, best_fd = "shared", fd_num
                elif best_state == "none":
                    best_state, best_fd = "unlocked", fd_num
    except OSError:
        return "none", None
    return best_state, best_fd


def inspect_self_lock_path(lock_path: Path) -> tuple[str, int | None]:
    """Classify lock_path strictly in /proc/self/fd, returning (state, fd_num)."""
    key = _regular_inode_key(lock_path)
    if key is None:
        return "none", None
    return _pid_inode_lock_state(os.getpid(), key)


def inspect_ancestor_lock_path(lock_path: Path) -> tuple[str, int | None]:
    """Classify lock_path across strict ancestors only, returning (state, ancestor_pid)."""
    key = _regular_inode_key(lock_path)
    if key is None:
        return "none", None
    fallback: tuple[str, int | None] = ("none", None)
    for pid in process_chain()[1:]:
        state, _fd = _pid_inode_lock_state(pid, key)
        if state == "exclusive":
            return "exclusive", pid
        if state == "shared":
            fallback = ("shared", pid)
        elif state == "unlocked" and fallback[0] == "none":
            fallback = ("unlocked", pid)
    return fallback


def names_same_file(descriptor: int, path: Path) -> bool:
    """Return whether path still names the exact regular unlinked-free inode held by descriptor."""
    try:
        named = path.lstat()
        held = os.fstat(descriptor)
    except OSError:
        return False
    return (
        stat.S_ISREG(named.st_mode)
        and (held.st_dev, held.st_ino) == (named.st_dev, named.st_ino)
        and held.st_nlink == named.st_nlink == 1
    )
