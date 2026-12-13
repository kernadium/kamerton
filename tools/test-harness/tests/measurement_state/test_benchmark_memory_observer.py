"""Counter coverage and actual bounded-drain wiring; no engine qualification."""

from __future__ import annotations

import os
import resource
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.jsonio import require_array, require_object
from kamerton_benchmark.machine import measurement_memory_observer as observer
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.measurement_memory import validate_memory
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.supervision.process_supervision import (
    GuardExecStatus,
    ProcessObservations,
    drain_bounded,
)

_BASELINE_AND_FINAL_ATTEMPTS = 2


@pytest.fixture(autouse=True)
def _private_gpu_lease(tmp_path: Path) -> Iterator[None]:
    gpu_lock = tmp_path / "memory-observer-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("memory-observer-unit-test", lock_path=gpu_lock):
        yield


def test_should_preserve_failed_counter_attempt_when_a_later_graphics_sample_succeeds(
    tmp_path: Path,
) -> None:
    # Given: readable unified-device VRAM/GTT baselines and an unavailable first GTT sample.
    device = tmp_path / "sys/class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text("10")
    gtt = device / "mem_info_gtt_used"
    gtt.write_text("100")
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")
    gtt.write_text("not-an-integer")
    sampler.poll(set(), force=True)
    gtt.write_text("500")

    # When: a later actual read succeeds after the failed counter attempt.
    sampler.poll(set(), force=True)
    observed = sampler.finish()

    # Then: both pools and baseline delta remain distinct, and failure coverage is not erased.
    validate_memory(observed)
    graphics = require_object(observed["graphics_memory"], "graphics")
    reading = require_object(require_array(graphics["devices"], "devices")[0], "device")
    pool = require_object(reading["gtt"], "GTT")
    assert (
        pool["baseline_bytes"],
        pool["maximum_delta_bytes"],
        pool["attempt_count"],
        pool["failure_count"],
    ) == (100, 400, 2, 1)
    assert pool["reason"] is not None and graphics["failure_count"] == 1


def test_should_keep_live_process_readings_when_an_owned_census_also_contains_a_zombie(
    tmp_path: Path,
) -> None:
    # Given: one live address space and a kernel-shaped zombie without VmRSS/VmHWM.
    for pid, status in (
        (11, "State:\tS\nVmRSS: 2 kB\nVmHWM: 9 kB\n"),
        (12, "State:\tZ (zombie)\n"),
    ):
        directory = tmp_path / "proc" / str(pid)
        directory.mkdir(parents=True)
        (directory / "status").write_text(status)
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")

    # When: the last forced observation is made before a full interval has elapsed.
    sampler.poll({11, 12}, force=True)
    observed = sampler.finish()

    # Then: live memory and separately labeled HWM survive; no GPU is invented.
    validate_memory(observed)
    assert require_object(observed["main_memory"], "main")["value_bytes"] == 2 * 1024
    assert require_object(observed["process_high_water"], "HWM")["value_bytes"] == 9 * 1024
    assert observed["final_poll_attempted"] is True
    assert (
        require_object(observed["graphics_memory"], "graphics")["reason"]
        == "graphics_inventory_unavailable"
    )


def test_should_refuse_complete_graphics_reading_when_only_vram_has_a_prelaunch_baseline(
    tmp_path: Path,
) -> None:
    # Given: a visible graphics device with VRAM but no GTT counter or baseline.
    device = tmp_path / "sys/class/drm/card0/device"
    device.mkdir(parents=True)
    (device / "mem_info_vram_used").write_text("123")
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")

    # When: the external observer attempts both required pools.
    sampler.poll(set(), force=True)
    observation = sampler.finish()

    # Then: a valid VRAM sample cannot stand in for the missing unified-memory pool.
    validate_memory(observation)
    graphics = require_object(observation["graphics_memory"], "graphics")
    pools = require_object(require_array(graphics["devices"], "devices")[0], "device")
    assert graphics["status"] == "unknown"
    assert require_object(pools["vram"], "VRAM")["status"] == "observed"
    assert require_object(pools["gtt"], "GTT")["value_bytes"] is None


def test_should_observe_real_owned_child_when_the_existing_drain_callback_runs(
    tmp_path: Path,
) -> None:
    # Given: a bounded ordinary child which exits only after its external counter was read.
    sampler = MemorySampler(sys_root=tmp_path / "no-sys")
    process = subprocess.Popen(
        [sys.executable, "-c", "import os; os.read(0,1); os.write(1,b'done')"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    released = False

    def observe(owned: set[int]) -> None:
        nonlocal released
        sampler.poll(owned, force=True)
        reading = require_object(sampler.finish()["main_memory"], "main")
        if not released and reading["status"] == "observed" and reading["value_bytes"]:
            assert process.stdin is not None
            process.stdin.write(b"x")
            process.stdin.flush()
            released = True

    try:
        # When: the production bounded pipe drain invokes its process-observation hook.
        stdout, _stderr, outcome, _tracked = drain_bounded(
            process,
            LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
            lambda: False,
            process_observations=ProcessObservations(observe, sampler.reaped),
        )
        process.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
        for stream in (process.stdin, process.stdout, process.stderr):
            if stream is not None:
                stream.close()

    # Then: the real hook, rather than a manually populated sidecar, supplied an observed reading.
    assert released and stdout == b"done" and outcome == "completed"
    assert require_object(sampler.finish()["main_memory"], "main")["status"] == "observed"


@pytest.mark.parametrize(
    "fault",
    [pytest.param("unreadable", id="unreadable-inventory"), pytest.param("bound", id="over-bound")],
)
def test_should_balance_failed_attempts_when_prelaunch_graphics_inventory_cannot_be_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    # Given: the real baseline reader encounters either permission failure or its device bound.
    def refused(_root: Path) -> list[Path]:
        if fault == "unreadable":
            raise PermissionError("TEST_ONLY refused graphics inventory")
        raise ValueError("TEST_ONLY graphics inventory exceeds bound")

    monkeypatch.setattr(observer, "graphics_cards", refused)

    # When: baseline and terminal device observation both fail.
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")
    sampler.poll(set(), force=True)
    document = sampler.finish()

    # Then: limitations stay valid unknown observations, never a schema/cell failure.
    validate_memory(document)
    graphics = require_object(document["graphics_memory"], "graphics")
    assert graphics["attempt_count"] == graphics["failure_count"] == _BASELINE_AND_FINAL_ATTEMPTS
    assert graphics["status"] == "unknown"


def test_should_count_one_failed_attempt_when_multiple_visible_device_pools_fail(
    tmp_path: Path,
) -> None:
    # Given: two visible devices whose VRAM/GTT baseline counters are absent.
    for name in ("card0", "card1"):
        (tmp_path / "sys/class/drm" / name / "device").mkdir(parents=True)
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")

    # When: one poll encounters failures on both devices.
    sampler.poll(set(), force=True)
    document = sampler.finish()

    # Then: overall failure counts are per attempt, not multiplied by devices or pools.
    validate_memory(document)
    graphics = require_object(document["graphics_memory"], "graphics")
    assert graphics["attempt_count"] == graphics["failure_count"] == _BASELINE_AND_FINAL_ATTEMPTS


@pytest.mark.parametrize(
    "state,stat,expected",
    [
        pytest.param("Z", "11 (child) Z 1 1 1 0 0 0", 7 * 1024, id="confirmed-zombie"),
        pytest.param("R", "11 (child) R 1 1 1 0 0 4", 7 * 1024, id="nonzombie-pf-exiting"),
        pytest.param(
            "R", "11 (child) R 1 1 1 0 0 0", None, id="nonexiting-missing-counter-refused"
        ),
        pytest.param("R", "11 (child) R 1 1 1 0 0 -4", None, id="malformed-negative-flags-refused"),
        pytest.param("R", "11 (child) R 1", None, id="truncated-stat-flags-refused"),
        pytest.param("R", "11 (child R 1", None, id="missing-stat-comm-boundary-refused"),
    ],
)
def test_should_preserve_rss_completeness_when_a_child_lacks_rss_during_its_status_read(
    tmp_path: Path,
    state: str,
    stat: str,
    expected: int | None,
) -> None:
    # Given: a readable peer and a no-RSS child with explicit flags, not an inferred exit.
    child = tmp_path / "proc/11"
    peer = tmp_path / "proc/12"
    child.mkdir(parents=True)
    peer.mkdir()
    (child / "status").write_text(f"State: {state}\n")
    (child / "stat").write_text(stat + "\n")
    (peer / "status").write_text("State: S\nVmRSS: 7 kB\nVmHWM: 9 kB\n")
    sampler = MemorySampler(tmp_path / "proc", tmp_path / "sys")

    # When: the production reader checks both ownership entries and the child's PF_EXITING bit.
    sampler.poll({11, 12}, force=True)
    document = sampler.finish()

    # Then: only confirmed exit is skipped; unexplained missing data remains incomplete.
    validate_memory(document)
    reading = require_object(document["main_memory"], "RSS")
    assert reading["value_bytes"] == expected
    assert reading["failure_count"] == (1 if expected is None else 0)


@pytest.mark.parametrize(
    "status,expected",
    [
        pytest.param(b"", False, id="guard-dies-before-exec"),
        pytest.param(b"R" + (123).to_bytes(8, "big") + b"F", False, id="exec-failed-after-ready"),
        pytest.param(b"RR", False, id="malformed-guard-status"),
        pytest.param(b"R", False, id="ready-without-floor"),
        pytest.param(b"R" + (123).to_bytes(8, "big"), True, id="ready-floor-plus-exec-close"),
    ],
)
def test_should_require_ready_and_clean_exec_close_when_guard_status_pipe_reaches_eof(
    status: bytes, expected: bool
) -> None:
    # Given: the actual bounded guard channel with a planted terminal status.
    guard = GuardExecStatus()
    if status:
        os.write(guard.write_fd, status)
    guard.spawned()
    try:
        # When: the observer drains the ready bytes and then the close-on-exec EOF.
        first = guard.started()
        final = guard.started()
        floor = guard.floor_kb()
    finally:
        guard.close()

    # Then: EOF alone and failed/malformed handoffs never prove engine-start sampling eligibility.
    assert first is final is expected
    assert floor == (123 if expected else None)


@pytest.mark.parametrize(
    "counter",
    [
        pytest.param(-1, id="negative-kernel-counter"),
        pytest.param(observer.MAXIMUM_COUNTER, id="counter-exceeds-json-domain"),
    ],
)
def test_should_preserve_unknown_when_wait4_high_water_exceeds_its_integer_domain(
    tmp_path: Path,
    counter: int,
) -> None:
    # Given: synthetic malformed wait4 usage, not an actual hardware measurement.
    sampler = MemorySampler(sys_root=tmp_path / "no-sys")
    usage = cast(resource.struct_rusage, SimpleNamespace(ru_maxrss=counter))

    # When: the real reap observer admits the kernel counter's byte domain.
    sampler.reaped(11, usage, preexec_floor_kb=0)
    document = sampler.finish()

    # Then: rejection remains a reasoned unknown reading without clamping or zero substitution.
    validate_memory(document)
    reading = require_object(document["process_high_water"], "high water")
    assert reading["status"] == "unknown" and reading["value_bytes"] is None
    assert reading["attempt_count"] == reading["failure_count"] == 1
