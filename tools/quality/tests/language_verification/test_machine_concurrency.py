"""Machine-level concurrency controls: memory-reserve stampede guard, cgroup, and thread bounds."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest
from kamerton_build import gpu_authority
from kamerton_build.gpu_authority import GpuWaitCancelledError
from kamerton_quality import (
    execution_resources,
    lane_locks,
    machine_concurrency,
    resource_classification,
)

pytestmark = pytest.mark.timing

ROOT = Path(__file__).resolve().parents[4]
MIB = 1024 * 1024
RESERVE_BYTES = 16 * 1024 * MIB
FOOTPRINT_BYTES = 4 * 1024 * MIB
CONSTANT_TWO_LANE_BYTES = 24 * 1024 * MIB
CONSTANT_ONE_LANE_BYTES = 18 * 1024 * MIB
BELOW_FLOOR_BYTES = 4 * 1024 * MIB
CGROUP_MAX_BYTES = 20 * 1024 * MIB
CGROUP_CURRENT_BYTES = 12 * 1024 * MIB
CGROUP_INACTIVE_FILE_BYTES = 4 * 1024 * MIB
EXPECTED_CGROUP_HEADROOM = 12 * 1024 * MIB
POLL_SECONDS = 0.01
SETTLE_SECONDS = 10.0
WAIT_TIMEOUT_SECONDS = 5.0
NESTED_PYTEST_LIMIT_SECONDS = 45.0
HOLD_SECONDS = 0.12
CANCEL_DELAY_SECONDS = 0.05
TWO_LANES = 2
THREE_LANES = 3
SIX_STARTERS = 6
FOUR_THREADS = 4


def test_should_classify_timing_exclusive_gates_and_coverage_when_checking_markers() -> None:
    # Given: pytest gate commands with/without the timing marker and coverage command entries.
    timing_argv = (".venv/bin/python", "-m", "pytest", "-m", "timing", "tools/benchmark-tui/tests")
    normal_argv = (
        ".venv/bin/python",
        "-m",
        "pytest",
        "-m",
        "not timing",
        "tools/benchmark-tui/tests",
    )
    quality_normal = (".venv/bin/python", "-m", "pytest", "-m", "not timing", "tools/quality/tests")
    quality_timing = (".venv/bin/python", "-m", "pytest", "-m", "timing", "tools/quality/tests")
    # When: resource_classification evaluates timing exclusivity for gates and coverage commands.
    checks = (
        resource_classification.is_timing_exclusive_gate("benchmark_tui", "test", timing_argv),
        resource_classification.is_timing_exclusive_gate("benchmark_tui", "test", normal_argv),
        resource_classification.is_timing_exclusive_gate("quality_tools", "test", quality_normal),
        resource_classification.is_timing_exclusive_gate("quality_tools", "test", quality_timing),
        resource_classification.is_timing_exclusive_gate("quality_tools", "test", ("pytest",)),
        resource_classification.is_timing_exclusive_gate(
            "smoke_harness",
            "test",
            (".venv/bin/python", "-m", "pytest", "tools/test-harness/tests"),
        ),
        resource_classification.is_timing_exclusive_gate(
            "smoke_harness", "test", (".venv/bin/python", "-m", "kamerton_smoke", "selftest")
        ),
        resource_classification.is_timing_exclusive_coverage({"id": "python_quality_coverage_run"}),
        resource_classification.is_timing_exclusive_coverage({"id": "python_harness_coverage_run"}),
        resource_classification.is_timing_exclusive_coverage({"id": "python_coverage_run"}),
        resource_classification.is_timing_exclusive_coverage(
            {"id": "dotnet_coverlet_optimized_json"}
        ),
        resource_classification.is_timing_exclusive_coverage(
            {"id": "dotnet_coverlet_educational_json"}
        ),
        resource_classification.is_timing_exclusive_gate(
            "dotnet_optimized",
            "test",
            (
                "dotnet",
                "test",
                "src/dotnet/Kamerton.Optimized.Tests/Kamerton.Optimized.Tests.csproj",
                "--filter",
                "Category=Allocation",
            ),
        ),
        resource_classification.is_timing_exclusive_gate(
            "dotnet_optimized",
            "test",
            (
                "dotnet",
                "test",
                "src/dotnet/Kamerton.Optimized.Tests/Kamerton.Optimized.Tests.csproj",
                "--filter",
                "Category!=Allocation",
            ),
        ),
    )
    # Then: timing-selected and process-reaping suites are marked exclusive; normal suites are not.
    assert checks == (
        True,
        False,
        False,
        True,
        True,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    )


def _run_simultaneous_starters(gate: machine_concurrency.MemoryGate, count: int) -> int:
    start_barrier = threading.Barrier(count, timeout=WAIT_TIMEOUT_SECONDS)
    guard = threading.Lock()
    active = 0
    peak = 0

    def worker() -> None:
        nonlocal active, peak
        start_barrier.wait()
        with gate.slot():
            with guard:
                active += 1
                peak = max(peak, active)
            time.sleep(HOLD_SECONDS)
            with guard:
                active -= 1

    threads = [threading.Thread(target=worker) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=WAIT_TIMEOUT_SECONDS)
        assert not thread.is_alive()
    return peak


def test_should_prevent_simultaneous_start_stampede_when_available_memory_is_constant() -> None:
    # Given: a constant 24 GiB MemAvailable, 16 GiB reserve, 4 GiB footprint, and 6 starters.
    fake_now = [0.0]
    two_lane_gate = machine_concurrency.MemoryGate(
        reserve_bytes=RESERVE_BYTES,
        lane_footprint_bytes=FOOTPRINT_BYTES,
        settle_seconds=SETTLE_SECONDS,
        read_available=lambda: CONSTANT_TWO_LANE_BYTES,
        clock=lambda: fake_now[0],
        poll_seconds=POLL_SECONDS,
    )
    one_lane_gate = machine_concurrency.MemoryGate(
        reserve_bytes=RESERVE_BYTES,
        lane_footprint_bytes=FOOTPRINT_BYTES,
        settle_seconds=SETTLE_SECONDS,
        read_available=lambda: CONSTANT_ONE_LANE_BYTES,
        clock=lambda: fake_now[0],
        poll_seconds=POLL_SECONDS,
    )
    # When: 6 threads start simultaneously at the exact same instant against constant readings.
    peak_at_24g = _run_simultaneous_starters(two_lane_gate, SIX_STARTERS)
    peak_at_18g = _run_simultaneous_starters(one_lane_gate, SIX_STARTERS)
    # Also check that once earlier lanes have settled without growing, another lane is admitted.
    settled_third_admitted = False
    with two_lane_gate.slot(), two_lane_gate.slot():
        with two_lane_gate.try_slot() as before_settle:
            assert before_settle is False
        fake_now[0] = SETTLE_SECONDS + 1.0
        with two_lane_gate.try_slot() as after_settle:
            settled_third_admitted = after_settle
    # Then: simultaneous starters are strictly capped to (available - reserve) // footprint.
    assert peak_at_24g == TWO_LANES
    assert peak_at_18g == 1
    assert settled_third_admitted is True


def test_should_read_proc_cgroup_path_subtract_inactive_file_and_block_below_floor_when_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a nested /proc/self/cgroup hierarchy with reclaimable inactive_file page cache.
    gate = machine_concurrency.MemoryGate(
        reserve_bytes=RESERVE_BYTES,
        read_available=lambda: BELOW_FLOOR_BYTES,
        poll_seconds=POLL_SECONDS,
    )
    cancel = threading.Event()
    timer = threading.Timer(CANCEL_DELAY_SECONDS, cancel.set)
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(
        "MemTotal:       65536000 kB\nMemAvailable:   32768000 kB\n", encoding="ascii"
    )
    cgroup_root = tmp_path / "cgroup"
    work_dir = cgroup_root / "work"
    leaf_dir = work_dir / "leaf"
    leaf_dir.mkdir(parents=True)
    (leaf_dir / "memory.max").write_text("max\n", encoding="ascii")
    (work_dir / "memory.max").write_text(f"{CGROUP_MAX_BYTES}\n", encoding="ascii")
    (work_dir / "memory.current").write_text(f"{CGROUP_CURRENT_BYTES}\n", encoding="ascii")
    (work_dir / "memory.stat").write_text(
        f"anon 8589934592\ninactive_file {CGROUP_INACTIVE_FILE_BYTES}\n", encoding="ascii"
    )
    proc_cgroup = tmp_path / "proc-self-cgroup"
    proc_cgroup.write_text("0::/work/leaf\n", encoding="ascii")
    # When: below-floor wait is cancelled, nested cgroup headroom is read, and 0 MiB is checked.
    timer.start()
    try:
        with pytest.raises(GpuWaitCancelledError), gate.slot(cancel=cancel):
            pass
    finally:
        timer.cancel()
    headroom = machine_concurrency.read_mem_available_bytes(
        meminfo, cgroup_root=cgroup_root, proc_cgroup_path=proc_cgroup
    )
    monkeypatch.delenv(machine_concurrency.MEMORY_RESERVE_SETTING, raising=False)
    default_reserve = machine_concurrency.memory_reserve_bytes()
    monkeypatch.setenv(machine_concurrency.MEMORY_RESERVE_SETTING, "0")
    # Then: ancestor cgroup limit minus (current - inactive_file) governs, and 0 MiB is refused.
    assert headroom == EXPECTED_CGROUP_HEADROOM
    assert default_reserve == RESERVE_BYTES
    assert machine_concurrency.read_mem_available_bytes() > 0
    with pytest.raises(ValueError, match=machine_concurrency.MEMORY_RESERVE_SETTING):
        machine_concurrency.memory_reserve_bytes()


def test_should_bound_threads_across_toolchains_and_env_split_when_running_lanes(
    tmp_path: Path,
) -> None:
    # Given: envs covering OpenMP, BLAS, Julia, .NET, Mojo, make, env -S unsets, and NUMERICS-001.
    base_env = {
        "OMP_NUM_THREADS": "32",
        "OPENBLAS_NUM_THREADS": "1",
        "JULIA_NUM_THREADS": "16",
        "DOTNET_PROCESSOR_COUNT": "32",
        "MOJO_TEST_JOBS": "10",
        "MAKEFLAGS": "--keep-going -j16",
        "PATH": "/usr/bin",
    }
    # When: apply_thread_bounds runs across standard, stricter-make, env -S, and NUMERICS commands.
    bounded = machine_concurrency.apply_thread_bounds(("make", "test"), base_env, FOUR_THREADS)
    strict_make = machine_concurrency.apply_thread_bounds(
        ("make", "test"), {**base_env, "MAKEFLAGS": "-j2"}, FOUR_THREADS
    )
    split_unset = machine_concurrency.apply_thread_bounds(
        ("env", "-S", "-u RAYON_NUM_THREADS -u MAKEFLAGS", "cargo", "test"),
        base_env,
        FOUR_THREADS,
    )
    split_numerics = machine_concurrency.apply_thread_bounds(
        ("env", "-S", "OPENBLAS_CORETYPE=Haswell", "pytest"), base_env, FOUR_THREADS
    )
    # Then: every toolchain caps to 4, stricter pins stay, -S unsets/numerics & command_text work.
    assert bounded["OMP_NUM_THREADS"] == str(FOUR_THREADS)
    assert bounded["JULIA_NUM_THREADS"] == str(FOUR_THREADS)
    assert bounded["DOTNET_PROCESSOR_COUNT"] == str(FOUR_THREADS)
    assert bounded["MOJO_TEST_JOBS"] == str(FOUR_THREADS)
    assert bounded["MAKEFLAGS"] == f"--keep-going -j{FOUR_THREADS}"
    assert bounded["OPENBLAS_NUM_THREADS"] == "1"
    assert strict_make["MAKEFLAGS"] == "-j2"
    assert (
        "RAYON_NUM_THREADS" not in split_unset and split_unset["MAKEFLAGS"] == "--keep-going -j16"
    )
    assert split_numerics["OMP_NUM_THREADS"] == "32"
    assert gpu_authority.command_text(("env", "-S", "-u FOO BAR=1", "julia", "run.jl")) == (
        "julia run.jl"
    )
    assert machine_concurrency.threads_per_command(TWO_LANES) == max(
        1, len(os.sched_getaffinity(0)) // TWO_LANES
    )

    observed_path = tmp_path / "threads.json"
    probe = (
        sys.executable,
        "-c",
        (
            "import json, os, pathlib, sys; "
            "keys = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'JULIA_NUM_THREADS', "
            "'DOTNET_PROCESSOR_COUNT', 'MAKEFLAGS'); "
            "pathlib.Path(sys.argv[1]).write_text("
            "json.dumps({k: os.environ.get(k) for k in keys}), encoding='utf-8')"
        ),
        str(observed_path),
    )
    probe_env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES"}
    }
    probe_env.update(
        {
            "OMP_NUM_THREADS": "64",
            "OPENBLAS_NUM_THREADS": "1",
            "JULIA_NUM_THREADS": "16",
            "DOTNET_PROCESSOR_COUNT": "32",
            "MAKEFLAGS": "",
        }
    )
    with machine_concurrency.using_thread_limit(FOUR_THREADS):
        rc = execution_resources.run_forwarded(probe, cwd=ROOT, env=probe_env)
    assert rc == 0
    assert json.loads(observed_path.read_text(encoding="utf-8")) == {
        "OMP_NUM_THREADS": str(FOUR_THREADS),
        "OPENBLAS_NUM_THREADS": "1",
        "JULIA_NUM_THREADS": str(FOUR_THREADS),
        "DOTNET_PROCESSOR_COUNT": str(FOUR_THREADS),
        "MAKEFLAGS": f"-j{FOUR_THREADS}",
    }


def test_should_not_self_deadlock_when_quality_tests_run_under_parent_exclusive_lane_lock(
    tmp_path: Path,
) -> None:
    # Given: parent holds LOCK_EX on both KAMERTON_LANES_LOCK and the TMPDIR fallback machine.lanes.
    parent_lock = tmp_path / "parent.lanes"
    host_tmp = tmp_path / "host-tmp"
    fallback_dir = host_tmp / "kamerton-lanes"
    fallback_dir.mkdir(parents=True)
    fallback_lock = fallback_dir / "machine.lanes"
    child_env = {
        **os.environ,
        lane_locks.LANES_LOCK_SETTING: str(parent_lock),
        "TMPDIR": str(host_tmp),
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        "PYTEST_ADDOPTS": "",
        "PYTHONPATH": os.pathsep.join(
            str(ROOT / folder)
            for folder in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
        ),
    }
    selected_tests = " or ".join(
        (
            "test_should_stop_queued_rows_only_when_fail_fast_is_enabled",
            "test_should_reap_integrated_verifier_and_row_trees_when_process_group_stops",
            "test_should_enforce_cross_process_timing_exclusion_when_gpu_authority_is_unset",
            "test_should_acquire_lanes_lock_for_scoped_native_rows_when_gpu_plan_is_active",
        )
    )
    argv = (
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--basetemp",
        str(tmp_path / "child-basetemp"),
        "tools/quality/tests/build_frontdoor/fail_fast/test_check_fail_fast.py",
        "tools/quality/tests/language_verification/test_lane_locks.py",
        "-k",
        selected_tests,
    )
    route = execution_resources.StreamRoute(time_limit_seconds=NESTED_PYTEST_LIMIT_SECONDS)
    # When: child pytest runs supervised while inheriting both parent LOCK_EX descriptors.
    with (
        lane_locks.CrossProcessLaneLock(parent_lock).acquire(exclusive=True),
        lane_locks.CrossProcessLaneLock(fallback_lock).acquire(exclusive=True),
    ):
        exit_code = execution_resources.run_forwarded(argv, cwd=ROOT, env=child_env, route=route)
    # Then: every nested fail-fast and lane-lock test completes cleanly without self-deadlocking.
    assert exit_code == 0
