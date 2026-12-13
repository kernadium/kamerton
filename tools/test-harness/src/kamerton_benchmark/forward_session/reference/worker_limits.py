"""Container cgroup memory and CPU affinity sizing for parallel forward reference workers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# Estimated peak memory budget per spawned worker in bytes (1 GiB, bounding measured ~450-520 MiB
# Network-2 worker RSS plus allocator/OS headroom inside memory-limited containers).
ESTIMATED_WORKER_RAM_BYTES: Final = 1024 << 20
_PROC_MEMINFO: Final = Path("/proc/meminfo")
_CGROUP_MEMORY_MAX: Final = Path("/sys/fs/cgroup/memory.max")
_CGROUP_MEMORY_CURRENT: Final = Path("/sys/fs/cgroup/memory.current")
_DEFAULT_AVAILABLE_MEMORY_BYTES: Final = 16 << 30
_MAX_PARALLEL_WORKERS: Final = 32


def host_available_memory_bytes(meminfo_path: Path = _PROC_MEMINFO) -> int:
    """Read host MemAvailable from /proc/meminfo, falling back to 16 GiB if unavailable."""
    try:
        meminfo = meminfo_path.read_text(encoding="utf-8")
        for line in meminfo.splitlines():
            if line.startswith("MemAvailable:"):
                parts = line.split()
                return int(parts[1]) * 1024
    except OSError, ValueError, IndexError:
        pass
    return _DEFAULT_AVAILABLE_MEMORY_BYTES


def cgroup_available_memory_bytes(
    memory_max_path: Path = _CGROUP_MEMORY_MAX,
    memory_current_path: Path = _CGROUP_MEMORY_CURRENT,
) -> int | None:
    """Return remaining cgroup v2 memory headroom, or None when unlimited or absent."""
    try:
        raw_max = memory_max_path.read_text(encoding="utf-8").strip()
        if not raw_max or raw_max == "max":
            return None
        limit_bytes = int(raw_max)
        current_bytes = int(memory_current_path.read_text(encoding="utf-8").strip())
    except OSError, ValueError:
        return None
    if limit_bytes < 0 or current_bytes < 0:
        return None
    return max(0, limit_bytes - current_bytes)


def available_memory_bytes(
    *,
    meminfo_path: Path = _PROC_MEMINFO,
    cgroup_max_path: Path = _CGROUP_MEMORY_MAX,
    cgroup_current_path: Path = _CGROUP_MEMORY_CURRENT,
) -> int:
    """Return available memory bounded by both host /proc/meminfo and cgroup v2 limits."""
    host_available = host_available_memory_bytes(meminfo_path)
    cgroup_available = cgroup_available_memory_bytes(cgroup_max_path, cgroup_current_path)
    if cgroup_available is None:
        return host_available
    return min(host_available, cgroup_available)


def select_worker_count(
    count: int,
    *,
    max_workers: int | None = None,
    available_memory: int | None = None,
) -> int:
    """Bound spawned worker count by CPU affinity, example count, and available memory."""
    available = available_memory_bytes() if available_memory is None else available_memory
    ram_workers = max(1, available // ESTIMATED_WORKER_RAM_BYTES)
    cpu_workers = os.process_cpu_count() or 1
    worker_count = min(cpu_workers, count, _MAX_PARALLEL_WORKERS, ram_workers)
    if max_workers is not None:
        worker_count = min(worker_count, max_workers)
    return max(1, worker_count)


__all__ = [
    "ESTIMATED_WORKER_RAM_BYTES",
    "available_memory_bytes",
    "cgroup_available_memory_bytes",
    "host_available_memory_bytes",
    "select_worker_count",
]
