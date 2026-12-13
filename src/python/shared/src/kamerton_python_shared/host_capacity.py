"""Same host procfs/cgroup capacity query; neither free memory nor a reservation."""

import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Linux procfs row layouts, not model/materialization admission ceilings.
_MOUNTINFO_MINIMUM_FIELDS = 5
_MEMTOTAL_FIELD_COUNT = 3


@dataclass(frozen=True, slots=True)
class MaterializationLimit:
    byte_count: int
    source: str


def require_host_capacity(
    required: int,
    role: str,
    query_limit: Callable[[], MaterializationLimit | None],
) -> None:
    """Apply identical host extent admission; the engine supplies its capacity query."""
    if type(required) is not int or not 0 <= required <= sys.maxsize:
        raise ValueError(f"{role} aggregate byte extent is not representable")
    limit = query_limit()
    if limit is not None and required > limit.byte_count:
        raise MemoryError(
            f"{role} known-byte lower bound {required} exceeds {limit.byte_count} ({limit.source})"
        )


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except OSError, UnicodeError, ValueError:
        return []


def _unsigned_decimal(value: str) -> int | None:
    if not value.isascii() or not value.isdecimal():
        return None
    try:
        count = int(value)
    except ValueError:
        return None
    return count


def _unescape_mount(value: str) -> str:
    for encoded, decoded in ((r"\040", " "), (r"\011", "\t"), (r"\012", "\n"), (r"\134", "\\")):
        value = value.replace(encoded, decoded)
    return value


def _cgroup_limits(mount: str, process: str) -> list[MaterializationLimit]:
    before, separator, after = mount.partition(" - ")
    fields = before.split()
    if not separator or not after.startswith("cgroup2 ") or len(fields) < _MOUNTINFO_MINIMUM_FIELDS:
        return []
    mount_root = _unescape_mount(fields[3]).rstrip("/")
    if process != mount_root and not process.startswith(mount_root + "/"):
        return []
    root = Path(_unescape_mount(fields[4]))
    relative = process[len(mount_root) + 1 :] if process.startswith(mount_root + "/") else ""
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts:
        return []
    current = root / candidate
    limits: list[MaterializationLimit] = []
    while True:
        path = current / "memory.max"
        rows = _lines(path)
        count = _unsigned_decimal(rows[0].strip()) if rows else None
        if count is not None:
            limits.append(MaterializationLimit(count, f"runtime_query:{path}"))
        if current == root:
            return limits
        current = current.parent


def query_host_limit(proc_root: Path = Path("/proc")) -> MaterializationLimit | None:
    """The unchanged tighter physical/process limit, including visible finite ancestors."""
    limits: list[MaterializationLimit] = []
    for line in _lines(proc_root / "meminfo"):
        fields = line.split()
        if len(fields) == _MEMTOTAL_FIELD_COUNT and fields[0] == "MemTotal:" and fields[2] == "kB":
            count = _unsigned_decimal(fields[1])
            if count is not None and count > 0:
                limits.append(MaterializationLimit(count * 1024, "runtime_query:MemTotal"))
    for line in _lines(proc_root / "self/cgroup"):
        if line.startswith("0::"):
            for mount in _lines(proc_root / "self/mountinfo"):
                limits.extend(_cgroup_limits(mount, line[3:]))
            break
    return min(limits, key=lambda limit: limit.byte_count) if limits else None
