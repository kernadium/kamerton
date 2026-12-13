"""Container cgroup memory and CPU affinity bounds for parallel forward reference workers."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.reference import worker_limits
from kamerton_benchmark.forward_session.reference.worker_limits import (
    ESTIMATED_WORKER_RAM_BYTES,
    available_memory_bytes,
    select_worker_count,
)


def _write_meminfo(path: Path, available_kib: int) -> Path:
    path.write_text(
        f"MemTotal:       131130980 kB\nMemAvailable:   {available_kib} kB\n",
        encoding="utf-8",
    )
    return path


def test_should_cap_available_memory_and_workers_when_cgroup_memory_limit_is_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a host reporting 100 GiB available in /proc/meminfo and a 6 GiB cgroup limit
    # with 2 GiB already in use (leaving 4 GiB headroom).
    meminfo = _write_meminfo(tmp_path / "meminfo", 100 * 1024 * 1024)
    cgroup_max = tmp_path / "memory.max"
    cgroup_current = tmp_path / "memory.current"
    cgroup_max.write_text(f"{6 << 30}\n", encoding="utf-8")
    cgroup_current.write_text(f"{2 << 30}\n", encoding="utf-8")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 32)

    # When: querying available memory and selecting worker count for 251 examples.
    available = available_memory_bytes(
        meminfo_path=meminfo,
        cgroup_max_path=cgroup_max,
        cgroup_current_path=cgroup_current,
    )
    workers = select_worker_count(251, available_memory=available)

    # Then: cgroup headroom caps available memory to 4 GiB and bounds worker count accordingly.
    assert available == 4 << 30
    assert workers == max(1, (4 << 30) // ESTIMATED_WORKER_RAM_BYTES)


def test_should_clamp_to_one_worker_when_cgroup_memory_usage_reaches_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a cgroup whose current usage already meets or exceeds memory.max.
    meminfo = _write_meminfo(tmp_path / "meminfo", 100 * 1024 * 1024)
    cgroup_max = tmp_path / "memory.max"
    cgroup_current = tmp_path / "memory.current"
    cgroup_max.write_text(f"{4 << 30}\n", encoding="utf-8")
    cgroup_current.write_text(f"{5 << 30}\n", encoding="utf-8")
    monkeypatch.setattr(os, "process_cpu_count", lambda: 16)

    # When: querying available memory and selecting workers.
    available = available_memory_bytes(
        meminfo_path=meminfo,
        cgroup_max_path=cgroup_max,
        cgroup_current_path=cgroup_current,
    )
    workers = select_worker_count(251, available_memory=available)

    # Then: headroom clamps cleanly to 0 bytes and worker count falls back to 1.
    assert available == 0
    assert workers == 1


@pytest.mark.parametrize(
    "cgroup_state",
    [
        pytest.param("max-literal", id="cgroup-memory-max-unlimited"),
        pytest.param("absent", id="cgroup-files-absent"),
    ],
)
def test_should_use_host_meminfo_when_cgroup_memory_is_unlimited_or_absent(
    tmp_path: Path, cgroup_state: str
) -> None:
    # Given: host /proc/meminfo reporting 12 GiB available and an unlimited or absent cgroup limit.
    meminfo = _write_meminfo(tmp_path / "meminfo", 12 * 1024 * 1024)
    cgroup_max = tmp_path / "memory.max"
    cgroup_current = tmp_path / "memory.current"
    if cgroup_state == "max-literal":
        cgroup_max.write_text("max\n", encoding="utf-8")
        cgroup_current.write_text(f"{3 << 30}\n", encoding="utf-8")

    # When: querying available memory.
    available = available_memory_bytes(
        meminfo_path=meminfo,
        cgroup_max_path=cgroup_max,
        cgroup_current_path=cgroup_current,
    )

    # Then: host /proc/meminfo MemAvailable (12 GiB) is returned unchanged.
    assert available == 12 << 30


def test_should_honour_process_cpu_affinity_when_selecting_parallel_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: ample available memory (64 GiB) and process CPU affinity limited to 4 CPUs.
    affinity_cpus = 4
    monkeypatch.setattr(os, "process_cpu_count", lambda: affinity_cpus)
    monkeypatch.setattr(worker_limits, "available_memory_bytes", lambda: 64 << 30)

    # When: selecting workers for 251 examples without an explicit max_workers override.
    workers = select_worker_count(251)

    # Then: worker count honors os.process_cpu_count() rather than spawning 32 workers.
    assert workers == affinity_cpus
