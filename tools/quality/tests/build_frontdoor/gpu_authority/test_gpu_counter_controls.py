"""Unit and integration tests for GPU counter controls: memory floor, overlap, solo rerun, CLI.

All tests are CPU-only (zero GPU calls) and use isolated temporary lock files.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from kamerton_build import execution, gpu_authority, gpu_slots, native_rows, process_environment
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, GpuPlan, Job, Lease
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import execution_resources, integrated_gpu_authority

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority.gpu_counter_proof_support import (
    OVERLAP_ALWAYS_FAIL_SCRIPT,
    OVERLAP_FLAKY_SCRIPT,
    OVERLAP_HOLDER_SCRIPT,
    cli_env,
    overlap_pair_components,
    spawn_cli_worker,
    started_ids,
)
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    is_free,
    shared_lock,
    wait_until,
)

pytestmark = pytest.mark.timing

_MAX_TWO = 2
_MAX_FOUR = 4
_FLOOR_BYTES = 16 * 1024 * 1024 * 1024
_BELOW_FLOOR_BYTES = 8 * 1024 * 1024 * 1024
_ABOVE_FLOOR_BYTES = 32 * 1024 * 1024 * 1024
_SETTLE_SECONDS = 0.2
_USAGE_EXIT = 2


@pytest.mark.parametrize(
    "raw",
    ("0", "-1", "abc", "2.5", "", " 2", "02"),
    ids=("zero", "negative", "non-int", "float", "empty", "leading-space", "leading-zero"),
)
def test_should_refuse_invalid_max_slots_when_configured_via_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # Given: KAMERTON_GPU_AUTHORITY is valid and KAMERTON_GPU_MAX_SLOTS is invalid.
    monkeypatch.setenv(gpu_authority.SWITCH, str(shared_lock(tmp_path)))
    monkeypatch.setenv(gpu_authority.MAX_SLOTS_SWITCH, raw)
    # When: from_environment reads the invalid setting.
    with pytest.raises(BuildError, match=gpu_authority.MAX_SLOTS_SWITCH) as caught:
        gpu_authority.from_environment(None)
    # Then: it fails closed with usage error exit 2.
    assert caught.value.code == _USAGE_EXIT


def test_should_refuse_non_positive_max_slots_when_constructing_authority_directly(
    tmp_path: Path,
) -> None:
    # Given: a valid shared lock file.
    lock = shared_lock(tmp_path)
    # When: constructing GpuAuthority with max_slots < 1.
    with pytest.raises(BuildError, match=gpu_authority.MAX_SLOTS_SWITCH) as caught:
        GpuAuthority(lock, max_slots=0)
    # Then: construction fails closed with usage error exit 2.
    assert caught.value.code == _USAGE_EXIT


def test_should_defer_shared_admission_until_free_memory_meets_floor_when_below_reserve(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2 with available memory initially below the reserve floor.
    lock = shared_lock(tmp_path)
    available = [_BELOW_FLOOR_BYTES]
    admitted = threading.Event()
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=lambda: available[0],
    )
    outcomes: list[int] = []

    def run_job() -> None:
        def body(_lease: Lease | None) -> int:
            admitted.set()
            return 0

        outcomes.append(authority.run(Job(DECLARED, "mem-job", "cmd"), body))

    # When: the job starts while MemAvailable < reserve.
    worker = threading.Thread(target=run_job, daemon=True)
    worker.start()
    time.sleep(_SETTLE_SECONDS)
    assert not admitted.is_set()
    # And When: available memory rises above the reserve floor.
    available[0] = _ABOVE_FLOOR_BYTES
    worker.join(timeout=PATIENCE_SECONDS)
    # Then: the job admits and completes cleanly.
    assert admitted.is_set() and outcomes == [0] and is_free(lock)


def test_should_serialize_shared_start_admissions_one_at_a_time_when_threads_race(
    tmp_path: Path,
) -> None:
    # Given: four threads racing to admit under max_slots=4 with an instrumented memory probe.
    lock = shared_lock(tmp_path)
    guard = threading.Lock()
    in_probe = 0
    max_in_probe = 0
    release = threading.Event()
    entered = threading.Barrier(_MAX_FOUR)

    def probe_memory() -> int:
        nonlocal in_probe, max_in_probe
        with guard:
            in_probe += 1
            max_in_probe = max(max_in_probe, in_probe)
        time.sleep(0.03)
        with guard:
            in_probe -= 1
        return _ABOVE_FLOOR_BYTES

    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_FOUR,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=probe_memory,
    )

    def run_worker(index: int) -> None:
        def body(_lease: Lease | None) -> int:
            entered.wait(timeout=PATIENCE_SECONDS)
            assert release.wait(timeout=PATIENCE_SECONDS)
            return 0

        authority.run(Job(DECLARED, f"race-{index}", "cmd"), body)

    # When: all four admit simultaneously.
    threads = [
        threading.Thread(target=run_worker, args=(index,), daemon=True)
        for index in range(_MAX_FOUR)
    ]
    for thread in threads:
        thread.start()
    wait_until(lambda: entered.n_waiting == 0 or all(not worker.is_alive() for worker in threads))
    release.set()
    for thread in threads:
        thread.join(timeout=PATIENCE_SECONDS)
    # Then: admission.lock ensured at most one memory-floor check ran at a time.
    assert max_in_probe == 1 and is_free(lock)


def test_should_record_whole_run_overlap_for_both_jobs_when_inner_job_finishes_first(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2; Job A starts first, Job B runs strictly inside Job A's lifetime.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: 1024,
    )
    a_entered, b_done = threading.Event(), threading.Event()
    leases: dict[str, Lease] = {}

    def run_a() -> None:
        with authority.held(Job(DECLARED, "job-a", "cmd-a")) as lease:
            leases["a"] = lease
            a_entered.set()
            assert b_done.wait(timeout=PATIENCE_SECONDS)
            lease.exit_status = 0

    def run_b() -> None:
        assert a_entered.wait(timeout=PATIENCE_SECONDS)
        with authority.held(Job(DECLARED, "job-b", "cmd-b")) as lease:
            leases["b"] = lease
            lease.exit_status = 0
        b_done.set()

    # When: A and B run with B nested strictly inside A, followed by a solo Job C.
    ta = threading.Thread(target=run_a, daemon=True)
    tb = threading.Thread(target=run_b, daemon=True)
    ta.start()
    tb.start()
    ta.join(timeout=PATIENCE_SECONDS)
    tb.join(timeout=PATIENCE_SECONDS)
    with authority.held(Job(DECLARED, "job-c", "cmd-c")) as lease_c:
        lease_c.exit_status = 0
    # Then: BOTH A and B record overlapped=True (even though B exited first), while C is False.
    assert leases["a"].overlapped is True
    assert leases["b"].overlapped is True
    assert lease_c.overlapped is False
    logged = {
        row["job"]: row
        for row in (json.loads(line) for line in authority.log.read_text().splitlines())
    }
    assert logged["job-a"]["overlapped"] is True
    assert logged["job-b"]["overlapped"] is True
    assert logged["job-c"]["overlapped"] is False


def test_should_rerun_failed_shared_native_row_alone_and_record_recovery_when_overlapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two concurrent GPU native rows under max_slots=2; row 2 fails only while overlapping
    # row 1 and succeeds when rerun alone (exclusive).
    monkeypatch.setenv("KAMERTON_SIDE_BY_SIDE_COMMANDS", "2")
    monkeypatch.setenv(gpu_slots.MEMORY_RESERVE_SWITCH, "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: 1024,
    )
    h1_ready, r2_failed = tmp_path / "h1.ready", tmp_path / "r2.failed"
    r1_argv = (sys.executable, "-c", OVERLAP_HOLDER_SCRIPT, str(h1_ready), str(r2_failed))
    r2_argv = (sys.executable, "-c", OVERLAP_FLAKY_SCRIPT, str(h1_ready), str(r2_failed))
    components, options = overlap_pair_components(authority, r1_argv, r2_argv)
    logs = tmp_path / "logs"
    logs.mkdir()
    # When: both rows run side by side under native_rows.run_rows.
    passed, commands = native_rows.run_rows(Registry.load(ROOT), components, options, {}, logs)
    # Then: overall run passes, overlap failure & solo recovery are recorded, and log has solo.
    assert passed is True
    by_comp = {entry["component"]: entry for entry in commands}
    assert by_comp["cpp_hip"]["observed_exit"] == 0
    assert by_comp["cpp_kokkos"]["observed_exit"] == 0
    assert by_comp["cpp_kokkos"]["overlap_failure_recovered_solo"] is True
    assert by_comp["cpp_kokkos"]["overlap_first_exit"] == 1
    assert Path(str(by_comp["cpp_kokkos"]["solo_rerun_log"])).name.endswith(".solo")
    logged = [json.loads(line) for line in authority.log.read_text().splitlines()]
    solo_entries = [row for row in logged if row["solo_rerun"] is True]
    assert len(solo_entries) == 1
    assert solo_entries[0]["mode"] == "exclusive" and solo_entries[0]["exit_status"] == 0


def test_should_report_real_failure_when_solo_rerun_after_overlap_still_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two concurrent GPU rows where row 2 fails both under overlap and when rerun alone.
    monkeypatch.setenv("KAMERTON_SIDE_BY_SIDE_COMMANDS", "2")
    monkeypatch.setenv(gpu_slots.MEMORY_RESERVE_SWITCH, "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: 1024,
    )
    h1_ready, r2_ran = tmp_path / "h1.ready", tmp_path / "r2.ran"
    r1_argv = (sys.executable, "-c", OVERLAP_HOLDER_SCRIPT, str(h1_ready), str(r2_ran))
    r2_argv = (sys.executable, "-c", OVERLAP_ALWAYS_FAIL_SCRIPT, str(h1_ready), str(r2_ran))
    components, options = overlap_pair_components(authority, r1_argv, r2_argv)
    logs = tmp_path / "logs-fail"
    logs.mkdir()
    # When: both rows run.
    passed, commands = native_rows.run_rows(Registry.load(ROOT), components, options, {}, logs)
    # Then: run fails with exit 4 and marks overlap_failure_recovered_solo=False.
    assert passed is False
    by_comp = {entry["component"]: entry for entry in commands}
    assert by_comp["cpp_kokkos"]["observed_exit"] == _MAX_FOUR
    assert by_comp["cpp_kokkos"]["overlap_failure_recovered_solo"] is False


def test_should_rerun_alone_via_cli_and_report_status_when_rerun_on_overlap_enabled(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2 with a sibling subprocess holding slot 1 and a CLI command with
    # --rerun-on-overlap that fails in shared mode and passes when rerun alone.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    release_holder = tmp_path / "holder.rel"
    holder = spawn_cli_worker(
        lock, "holder", (started_dir, release_holder, tmp_path / "events.log"), max_slots="2"
    )
    wait_until(lambda: "holder" in started_ids(started_dir))
    snap = gpu_authority.status(GpuAuthority(lock, max_slots=_MAX_TWO))
    first_done = tmp_path / "first.done"
    cli_script = (
        "import os, pathlib, sys\n"
        "if os.environ.get('KAMERTON_GPU_SOLO_RERUN') == '1':\n"
        "    assert os.environ.get('KAMERTON_GPU_RUN_MODE') == 'exclusive'\n"
        "    raise SystemExit(0)\n"
        "assert os.environ.get('KAMERTON_GPU_RUN_MODE') == 'shared'\n"
        "pathlib.Path(sys.argv[1]).write_text('done')\n"
        "raise SystemExit(1)\n"
    )
    # When: CLI runs with --rerun-on-overlap beside the active sibling holder.
    with subprocess.Popen(
        [
            sys.executable,
            "-m",
            "kamerton_build.gpu_authority",
            "run",
            "--lane",
            "flaky-overlap",
            "--rerun-on-overlap",
            "--",
            sys.executable,
            "-c",
            cli_script,
            str(first_done),
        ],
        cwd=ROOT,
        env=cli_env(lock, max_slots="2"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as proc:
        wait_until(first_done.exists)
        release_holder.write_text("go", encoding="utf-8")
        assert holder.wait(timeout=PATIENCE_SECONDS) == 0
        stdout, stderr = proc.communicate(timeout=PATIENCE_SECONDS)
        returncode = proc.returncode
    # Then: CLI passes after solo rerun and status reported slot 1 in shared mode.
    assert returncode == 0, f"stdout={stdout!r} stderr={stderr!r}"
    assert "passed on solo rerun" in stderr
    assert snap["state"] == "held" and snap["mode"] == "shared" and snap["max_slots"] == _MAX_TWO
    assert isinstance(snap["active_slots"], list) and len(snap["active_slots"]) == 1


def test_should_classify_timing_commands_and_refuse_wrapper_when_shared_slot_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: timing and ordinary commands, plus a shared slot lease on a temporary lock file.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: 1024,
    )
    # When: classifying timing commands and checking require_wrapper under a shared slot.
    assert gpu_slots.is_gpu_timing_command("hardware_limits_native", "test", ("ctest",))
    assert gpu_slots.is_gpu_timing_command("other", "test", ("./kamerton", "bench", "run"))
    assert gpu_slots.is_gpu_timing_command("other", "test", ("python", "-m", "kamerton_benchmark"))
    assert gpu_slots.is_gpu_timing_command("other", "test", ("pytest", "-m", "timing"))
    assert gpu_slots.is_gpu_timing_command("other", "test", ("./run_soak.sh",))
    assert not gpu_slots.is_gpu_timing_command("cpp_hip", "test", ("ctest", "-R", "gate-device"))
    assert not gpu_slots.is_gpu_timing_command("other", "test", ("pytest", "-m", "not timing"))
    monkeypatch.setenv(gpu_slots.EXCLUSIVE_ONLY_SWITCH, "1")
    assert gpu_slots.is_gpu_timing_command("cpp_hip", "test", ("ctest",))
    monkeypatch.delenv(gpu_slots.EXCLUSIVE_ONLY_SWITCH)
    # Then: require_wrapper refuses when caller holds a shared slot rather than an exclusive lock.
    with (
        authority.held(Job(DECLARED, "shared-holder", "cmd")) as lease,
        pytest.raises(BuildError, match="exclusive GPU access"),
    ):
        lease.exit_status = 0
        gpu_authority.require_wrapper(lock, "bench")


def test_should_strip_max_slots_from_native_children_when_authority_is_configured(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: KAMERTON_GPU_MAX_SLOTS is set in the caller environment and an active integrated plan.
    lock = shared_lock(tmp_path)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    monkeypatch.setenv(gpu_authority.MAX_SLOTS_SWITCH, "4")
    # When: building a native child environment and applying an active integrated plan.
    native_env = execution.environment(root=ROOT)
    plan = GpuPlan(GpuAuthority(lock, max_slots=_MAX_FOUR), {})
    with integrated_gpu_authority.using_plan(plan):
        _argv, child_env, _route = integrated_gpu_authority.apply_to_launch(
            ("python", "-c", "pass"),
            {gpu_authority.MAX_SLOTS_SWITCH: "4", gpu_authority.SWITCH: str(lock), "KEEP": "1"},
            execution_resources.StreamRoute(),
        )
    # Then: KAMERTON_GPU_MAX_SLOTS is in GPU_AUTHORITY_VARIABLES (forwarded to host, stripped from
    # children), and per-GPU slot_directories cleanly separate future multi-GPU roots.
    assert gpu_authority.MAX_SLOTS_SWITCH in process_environment.GPU_AUTHORITY_VARIABLES
    assert gpu_authority.MAX_SLOTS_SWITCH not in native_env
    assert gpu_authority.MAX_SLOTS_SWITCH not in child_env and child_env["KEEP"] == "1"
    default_slots, default_prio = gpu_slots.slot_directories(lock)
    gpu1_slots, gpu1_prio = gpu_slots.slot_directories(lock, device_id="1")
    assert (
        default_slots == lock.parent / "gpu-slots" and default_prio == lock.parent / "gpu-priority"
    )
    assert gpu1_slots == lock.parent / "gpu-1" / "gpu-slots"
    assert gpu1_prio == lock.parent / "gpu-1" / "gpu-priority"


@pytest.mark.parametrize(
    ("max_slots", "exclusive"),
    (pytest.param(_MAX_TWO, True, id="max-slots-2-exclusive"), pytest.param(1, False, id="max-1")),
)
def test_should_defer_exclusive_admission_and_hold_drain_when_memory_is_below_floor(
    tmp_path: Path, max_slots: int, exclusive: bool
) -> None:
    # Given: exclusive admission with MemAvailable initially 0 (< reserve 1024).
    lock = shared_lock(tmp_path)
    _, priority_dir = gpu_slots.slot_directories(lock)
    available, probes = [0], [0]
    entered = threading.Event()
    outcomes: list[int] = []

    def read_mem() -> int:
        probes[0] += 1
        return available[0]

    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=max_slots,
        memory_reserve_bytes=lambda: _FLOOR_BYTES,
        read_mem_available_bytes=read_mem,
    )

    def run_exclusive() -> None:
        def body(_lease: Lease | None) -> int:
            entered.set()
            return 0

        outcomes.append(authority.run(Job(DECLARED, "excl-mem", "cmd", exclusive=exclusive), body))

    # When: the exclusive job waits while memory is below floor.
    worker = threading.Thread(target=run_exclusive, daemon=True)
    worker.start()
    wait_until(lambda: probes[0] >= 1)
    time.sleep(_SETTLE_SECONDS)
    assert not entered.is_set()
    if max_slots > 1:
        assert gpu_slots.has_live_exclusive_marker(priority_dir)
        cfg = gpu_slots.SharedAdmissionConfig(
            max_slots=_MAX_TWO,
            read_available=lambda: _ABOVE_FLOOR_BYTES,
            reserve_bytes=lambda: _FLOOR_BYTES,
        )
        assert gpu_slots.try_claim_shared_slot(lock, cfg, {"job": "sneak"}) == (
            None,
            "exclusive_drain",
        )
    # And When: memory recovers to >= reserve.
    available[0] = _FLOOR_BYTES
    worker.join(timeout=PATIENCE_SECONDS)
    # Then: body enters immediately after recovery, drain marker clears, and lock is free.
    assert entered.is_set() and outcomes == [0] and is_free(lock)
    assert not gpu_slots.has_live_exclusive_marker(priority_dir)
