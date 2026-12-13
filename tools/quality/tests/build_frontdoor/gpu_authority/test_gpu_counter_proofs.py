"""Real-subprocess proof tests for the machine-wide GPU counter and exclusive drain protocol.

Covers all five proof obligations plus (pid, starttime) liveness on exclusive drain markers,
using temporary lock files and lightweight subprocesses (zero GPU calls).
"""

from __future__ import annotations

import fcntl
import json
import os
import signal
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest
from kamerton_build import gpu_authority, gpu_slots, native_rows
from kamerton_build.gpu_authority import DECLARED, GpuAuthority, Job, Lease
from kamerton_build.registry import Registry

from tools.quality.tests.build_frontdoor.build_frontdoor_support import ROOT
from tools.quality.tests.build_frontdoor.gpu_authority.gpu_counter_proof_support import (
    CLI_WORKER,
    EXTERNAL_PROTOCOL_HOLDER,
    OVERLAP_FLAKY_SCRIPT,
    OVERLAP_HOLDER_SCRIPT,
    RAW_LAUNCHER,
    cli_env,
    overlap_pair_components,
    peak_concurrency,
    pid_alive,
    spawn_cli_worker,
    spawn_helper,
    started_ids,
)
from tools.quality.tests.build_frontdoor.gpu_authority_support import (
    PATIENCE_SECONDS,
    POLL_SECONDS,
    is_free,
    read_records,
    shared_lock,
    wait_until,
)

pytestmark = pytest.mark.timing

_MAX_TWO = 2
_FOUR_JOBS = 4
_THREE_JOBS = 3
_SETTLE_SECONDS = 0.25
_BACKDATE_SECONDS = 3600


def test_should_never_exceed_configured_max_slots_when_four_subprocesses_compete(
    tmp_path: Path,
) -> None:
    # Given: KAMERTON_GPU_MAX_SLOTS=2 and four separate CLI worker subprocesses.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    releases = {f"w{index}": tmp_path / f"release-w{index}" for index in range(_FOUR_JOBS)}
    workers = {
        wid: spawn_cli_worker(lock, wid, (started_dir, releases[wid], event_log), max_slots="2")
        for wid in releases
    }
    # When: all four compete; exactly two enter slots 1 and 2 first.
    wait_until(lambda: len(started_ids(started_dir)) == _MAX_TWO)
    time.sleep(_SETTLE_SECONDS)
    first_wave = started_ids(started_dir)
    assert len(first_wave) == _MAX_TWO
    assert {entry["slot"] for entry in first_wave.values()} == {"1", "2"}
    assert all(entry["mode"] == "shared" for entry in first_wave.values())
    # Release wave 1 one worker at a time so wave 2 enters 2-by-2 without ever exceeding 2.
    first_order = sorted(first_wave)
    first_released, second_released = first_order[0], first_order[1]
    releases[first_released].write_text("go", encoding="utf-8")
    assert workers[first_released].wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: len(started_ids(started_dir)) == _THREE_JOBS)
    time.sleep(_SETTLE_SECONDS)
    assert len(started_ids(started_dir)) == _THREE_JOBS
    releases[second_released].write_text("go", encoding="utf-8")
    assert workers[second_released].wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: len(started_ids(started_dir)) == _FOUR_JOBS)
    for wid, rel in releases.items():
        if wid not in {first_released, second_released}:
            rel.write_text("go", encoding="utf-8")
    codes = {wid: proc.wait(timeout=PATIENCE_SECONDS) for wid, proc in workers.items()}
    # Then: all four passed, peak active was exactly 2, and every run recorded overlap.
    assert all(code == 0 for code in codes.values())
    assert peak_concurrency(event_log) == _MAX_TWO
    entries = [json.loads(line) for line in lock.with_name("gpu.lock.log").read_text().splitlines()]
    assert len(entries) == _FOUR_JOBS
    assert all(entry["mode"] == "shared" and entry["overlapped"] is True for entry in entries)
    assert is_free(lock)


def test_should_drain_shared_slots_and_block_new_shared_work_when_timing_run_waits(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2 with two active shared workers running concurrently.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    _, priority_dir = gpu_slots.slot_directories(lock)
    rel_s1, rel_s2 = tmp_path / "rel-s1", tmp_path / "rel-s2"
    rel_excl, rel_s3 = tmp_path / "rel-excl", tmp_path / "rel-s3"
    s1 = spawn_cli_worker(lock, "s1", (started_dir, rel_s1, event_log), max_slots="2")
    s2 = spawn_cli_worker(lock, "s2", (started_dir, rel_s2, event_log), max_slots="2")
    wait_until(lambda: set(started_ids(started_dir)) == {"s1", "s2"})
    # When: a timing/exclusive run queues while s1 and s2 hold shared slots.
    excl = spawn_cli_worker(
        lock, "excl", (started_dir, rel_excl, event_log), max_slots="2", flags=(True, False)
    )
    wait_until(lambda: gpu_slots.has_live_exclusive_marker(priority_dir))
    # A new shared job arrives behind the drain marker while s1 exits and s2 stays active.
    s3 = spawn_cli_worker(lock, "s3", (started_dir, rel_s3, event_log), max_slots="2")
    rel_s1.write_text("go", encoding="utf-8")
    assert s1.wait(timeout=PATIENCE_SECONDS) == 0
    time.sleep(_SETTLE_SECONDS)
    assert set(started_ids(started_dir)) == {"s1", "s2"}
    # Now s2 exits -> excl starts alone, and s3 still cannot start beside excl.
    rel_s2.write_text("go", encoding="utf-8")
    assert s2.wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: "excl" in started_ids(started_dir))
    time.sleep(_SETTLE_SECONDS)
    started_during_excl = started_ids(started_dir)
    assert "s3" not in started_during_excl
    assert started_during_excl["excl"]["mode"] == "exclusive"
    assert started_during_excl["excl"]["slot"] is None
    # Finish excl -> s3 runs and exits cleanly.
    rel_excl.write_text("go", encoding="utf-8")
    assert excl.wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: "s3" in started_ids(started_dir))
    rel_s3.write_text("go", encoding="utf-8")
    assert s3.wait(timeout=PATIENCE_SECONDS) == 0
    # Then: excl had zero overlap with any shared job in the event log.
    events = [line.split()[:2] for line in event_log.read_text(encoding="utf-8").splitlines()]
    excl_start = events.index(["start", "excl"])
    assert events.index(["end", "excl"]) == excl_start + 1
    assert is_free(lock)


def test_should_exclude_between_build_tool_and_external_gpu_run_protocol_when_both_use_lock_root(
    tmp_path: Path,
) -> None:
    # Given: a shared lock root used by both the build tool (max_slots=2) and external gpu-run jobs.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    # When: an external LOCK_EX holder blocks build tool shared admission.
    ext_ex_ready, ext_ex_rel = tmp_path / "ext-ex.ready", tmp_path / "ext-ex.rel"
    ext_ex = spawn_helper(
        [
            sys.executable,
            "-c",
            EXTERNAL_PROTOCOL_HOLDER,
            str(lock),
            "exclusive",
            "0",
            str(ext_ex_ready),
            str(ext_ex_rel),
        ],
        os.environ,
    )
    wait_until(ext_ex_ready.exists)
    rel_b1 = tmp_path / "rel-b1"
    b1 = spawn_cli_worker(lock, "b1", (started_dir, rel_b1, event_log), max_slots="2")
    time.sleep(_SETTLE_SECONDS)
    # Then: b1 waits until external LOCK_EX exits, then takes slot 1 and blocks external LOCK_EX
    # while counting an external shared slot-2 holder toward max_slots=2.
    assert "b1" not in started_ids(started_dir)
    ext_ex_rel.write_text("go", encoding="utf-8")
    assert ext_ex.wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: "b1" in started_ids(started_dir))
    # Direction 2: build tool slot 1 blocks external LOCK_EX and counts external slot 2.
    assert gpu_slots.lock_hold_mode(lock) == "shared"
    probe_fd = os.open(lock, os.O_RDWR)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(probe_fd)
    ext_sh_ready, ext_sh_rel = tmp_path / "ext-sh.ready", tmp_path / "ext-sh.rel"
    ext_sh = spawn_helper(
        [
            sys.executable,
            "-c",
            EXTERNAL_PROTOCOL_HOLDER,
            str(lock),
            "shared",
            "2",
            str(ext_sh_ready),
            str(ext_sh_rel),
        ],
        os.environ,
    )
    wait_until(ext_sh_ready.exists)
    rel_b2 = tmp_path / "rel-b2"
    b2 = spawn_cli_worker(lock, "b2", (started_dir, rel_b2, event_log), max_slots="2")
    time.sleep(_SETTLE_SECONDS)
    assert "b2" not in started_ids(started_dir)
    ext_sh_rel.write_text("go", encoding="utf-8")
    assert ext_sh.wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: "b2" in started_ids(started_dir))
    assert started_ids(started_dir)["b2"]["slot"] == "2"
    rel_b1.write_text("go", encoding="utf-8")
    rel_b2.write_text("go", encoding="utf-8")
    assert b1.wait(timeout=PATIENCE_SECONDS) == 0
    assert b2.wait(timeout=PATIENCE_SECONDS) == 0
    assert is_free(lock)


def test_should_keep_slot_and_lock_held_until_worker_exits_when_launcher_is_sigkilled(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2 with holder 1 on slot 1 and a doomed CLI launcher on slot 2 whose
    # worker ignores SIGTERM until explicitly released (simulating in-flight GPU work).
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    rel_h1, rel_doomed = tmp_path / "rel-h1", tmp_path / "rel-doomed"
    rel_waiter = tmp_path / "rel-waiter"
    h1 = spawn_cli_worker(lock, "h1", (started_dir, rel_h1, event_log), max_slots="2")
    wait_until(lambda: "h1" in started_ids(started_dir))
    doomed = spawn_cli_worker(
        lock, "doomed", (started_dir, rel_doomed, event_log), max_slots="2", flags=(False, True)
    )
    wait_until(lambda: "doomed" in started_ids(started_dir))
    doomed_info = started_ids(started_dir)["doomed"]
    worker_pid = int(str(doomed_info["pid"]))
    slot_num = int(str(doomed_info["slot"]))
    slots_dir, _ = gpu_slots.slot_directories(lock)
    # When: the launcher is killed with SIGKILL while its worker still runs.
    os.kill(doomed.pid, signal.SIGKILL)
    doomed.wait(timeout=PATIENCE_SECONDS)
    waiter = spawn_cli_worker(lock, "waiter", (started_dir, rel_waiter, event_log), max_slots="2")
    time.sleep(_SETTLE_SECONDS)
    try:
        # Then: worker is still alive, slot lock stays held, and waiter cannot enter early.
        assert pid_alive(worker_pid)
        assert gpu_slots._probe_locked_slot(slots_dir / f"slot-{slot_num}.lock")
        assert "waiter" not in started_ids(started_dir)
        # Releasing the surviving worker frees the slot and waiter immediately enters.
        rel_doomed.write_text("go", encoding="utf-8")
        wait_until(lambda: not pid_alive(worker_pid))
        wait_until(lambda: "waiter" in started_ids(started_dir))
        assert started_ids(started_dir)["waiter"]["slot"] == str(slot_num)
    finally:
        rel_doomed.write_text("go", encoding="utf-8")
        rel_h1.write_text("go", encoding="utf-8")
        rel_waiter.write_text("go", encoding="utf-8")
        with suppress(ProcessLookupError):
            os.kill(worker_pid, signal.SIGKILL)
    assert h1.wait(timeout=PATIENCE_SECONDS) == 0
    assert waiter.wait(timeout=PATIENCE_SECONDS) == 0
    assert is_free(lock)


def test_should_keep_exclusive_lock_held_until_raw_worker_exits_when_launcher_is_sigkilled(
    tmp_path: Path,
) -> None:
    # Given: a max_slots=1 launcher spawning a worker directly with pass_fds=lease.descriptors.
    lock = shared_lock(tmp_path)
    worker_pid_file = tmp_path / "worker.pid"
    rel_worker = tmp_path / "rel-worker"
    launcher = spawn_helper(
        [sys.executable, "-c", RAW_LAUNCHER, str(lock), "1", str(worker_pid_file), str(rel_worker)],
        os.environ,
    )
    wait_until(worker_pid_file.exists)
    worker_pid = int(worker_pid_file.read_text(encoding="ascii").strip())
    # When: the launcher is SIGKILLed while the worker is still running.
    os.kill(launcher.pid, signal.SIGKILL)
    launcher.wait(timeout=PATIENCE_SECONDS)
    time.sleep(_SETTLE_SECONDS)
    try:
        # Then: gpu.lock stays kernel-locked until the surviving worker exits.
        assert pid_alive(worker_pid)
        assert not is_free(lock)
        rel_worker.write_text("go", encoding="utf-8")
        wait_until(lambda: not pid_alive(worker_pid))
        wait_until(lambda: is_free(lock))
    finally:
        rel_worker.write_text("go", encoding="utf-8")
        with suppress(ProcessLookupError):
            os.kill(worker_pid, signal.SIGKILL)


@pytest.mark.parametrize("setting", (None, "1"), ids=("unset-default", "explicit-one"))
def test_should_preserve_exclusive_behavior_when_max_slots_is_unset_or_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, setting: str | None
) -> None:
    # Given: KAMERTON_GPU_MAX_SLOTS unset (default) or "1".
    lock = shared_lock(tmp_path)
    if setting is None:
        monkeypatch.delenv(gpu_authority.MAX_SLOTS_SWITCH, raising=False)
    else:
        monkeypatch.setenv(gpu_authority.MAX_SLOTS_SWITCH, setting)
    monkeypatch.setenv(gpu_authority.SWITCH, str(lock))
    authority = gpu_authority.from_environment(None)
    assert authority is not None and authority.max_slots == 1
    # When: three separate subprocesses run under this setting.
    log = tmp_path / "held.log"
    script = (
        "import os, sys, time; from pathlib import Path\n"
        "from kamerton_build import gpu_authority\n"
        "from kamerton_build.gpu_authority import DECLARED, Job\n"
        "log = Path(sys.argv[1])\n"
        "auth = gpu_authority.from_environment(None)\n"
        "assert auth is not None\n"
        "def work(_lease):\n"
        "    with log.open('a') as fh: fh.write(f'start {os.getpid()} {time.time()}\\n')\n"
        "    time.sleep(0.15)\n"
        "    with log.open('a') as fh: fh.write(f'end {os.getpid()} {time.time()}\\n')\n"
        "    return 0\n"
        "raise SystemExit(auth.run(Job(DECLARED, 'exclusive', 'cmd'), work))\n"
    )
    env = cli_env(lock, max_slots=setting)
    procs = [
        spawn_helper([sys.executable, "-c", script, str(log)], env) for _ in range(_THREE_JOBS)
    ]
    codes = [proc.wait(timeout=PATIENCE_SECONDS) for proc in procs]
    # Then: strictly 1 at a time, no gpu-slots or gpu-priority created, exclusive log entries.
    assert codes == [0, 0, 0]
    records = sorted(read_records(log), key=lambda row: row[2])
    assert [kind for kind, _pid, _ts in records] == ["start", "end"] * _THREE_JOBS
    slots_dir, priority_dir = gpu_slots.slot_directories(lock)
    assert not slots_dir.exists() and not priority_dir.exists()
    entries = [json.loads(line) for line in lock.with_name("gpu.lock.log").read_text().splitlines()]
    assert len(entries) == _THREE_JOBS
    assert all(
        entry["mode"] == "exclusive"
        and entry["slot"] is None
        and entry["overlapped"] is False
        and entry["solo_rerun"] is False
        for entry in entries
    )


def test_should_reap_dead_exclusive_marker_and_admit_shared_work_when_waiter_is_sigkilled(
    tmp_path: Path,
) -> None:
    # Given: max_slots=2 with s1 active on slot 1 and an exclusive waiter that published its marker.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    _, priority_dir = gpu_slots.slot_directories(lock)
    rel_s1, rel_s2, rel_excl = tmp_path / "rel-s1", tmp_path / "rel-s2", tmp_path / "rel-excl"
    s1 = spawn_cli_worker(lock, "s1", (started_dir, rel_s1, event_log), max_slots="2")
    wait_until(lambda: "s1" in started_ids(started_dir))
    excl = spawn_cli_worker(
        lock, "excl", (started_dir, rel_excl, event_log), max_slots="2", flags=(True, False)
    )
    wait_until(lambda: len(list(priority_dir.glob("exclusive-*.json"))) == 1)
    marker = next(priority_dir.glob("exclusive-*.json"))
    # Even if marker mtime is backdated by an hour, live (pid, starttime) still blocks shared work.
    old_mtime = time.time() - _BACKDATE_SECONDS
    os.utime(marker, (old_mtime, old_mtime))
    assert gpu_slots.has_live_exclusive_marker(priority_dir, fresh_seconds=1.0)
    # When: the exclusive waiter is SIGKILLed while leaving its marker file on disk.
    os.kill(excl.pid, signal.SIGKILL)
    excl.wait(timeout=PATIENCE_SECONDS)
    assert marker.exists()
    # Then: a new shared worker immediately reaps the dead marker and enters slot 2 beside s1.
    began = time.monotonic()
    s2 = spawn_cli_worker(lock, "s2", (started_dir, rel_s2, event_log), max_slots="2")
    wait_until(lambda: "s2" in started_ids(started_dir))
    assert time.monotonic() - began < gpu_slots.DEFAULT_FRESH_SECONDS / 3
    assert not marker.exists()
    rel_s1.write_text("go", encoding="utf-8")
    rel_s2.write_text("go", encoding="utf-8")
    assert s1.wait(timeout=PATIENCE_SECONDS) == 0
    assert s2.wait(timeout=PATIENCE_SECONDS) == 0
    assert is_free(lock)


def test_should_auto_run_exclusive_when_cli_receives_benchmark_command(tmp_path: Path) -> None:
    # Given: max_slots=2 with a shared job active on slot 1.
    lock = shared_lock(tmp_path)
    started_dir = tmp_path / "started"
    started_dir.mkdir()
    event_log = tmp_path / "events.log"
    rel_s1, rel_bench = tmp_path / "rel-s1", tmp_path / "rel-bench"
    s1 = spawn_cli_worker(lock, "s1", (started_dir, rel_s1, event_log), max_slots="2")
    wait_until(lambda: "s1" in started_ids(started_dir))
    # When: CLI runs a command whose argv names roof_probe without passing --exclusive explicitly.
    bench = spawn_helper(
        [
            sys.executable,
            "-m",
            "kamerton_build.gpu_authority",
            "run",
            "--lane",
            "roof-probe",
            "--",
            sys.executable,
            "-c",
            CLI_WORKER,
            "roof_probe",
            str(started_dir),
            str(rel_bench),
            str(event_log),
            "0",
        ],
        cli_env(lock, max_slots="2"),
    )
    time.sleep(_SETTLE_SECONDS)
    # Then: roof_probe waits for s1 to finish and runs exclusively without overlap.
    assert "roof_probe" not in started_ids(started_dir)
    rel_s1.write_text("go", encoding="utf-8")
    assert s1.wait(timeout=PATIENCE_SECONDS) == 0
    wait_until(lambda: "roof_probe" in started_ids(started_dir))
    assert started_ids(started_dir)["roof_probe"]["mode"] == "exclusive"
    rel_bench.write_text("go", encoding="utf-8")
    assert bench.wait(timeout=PATIENCE_SECONDS) == 0
    assert is_free(lock)


def test_should_keep_non_overlapping_direct_authority_run_unmarked_when_alone(
    tmp_path: Path,
) -> None:
    # Given: GpuAuthority with max_slots=2 and a single non-overlapping job.
    lock = shared_lock(tmp_path)
    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: 1,
        read_mem_available_bytes=lambda: 1024,
    )
    seen: list[Lease] = []
    # When: one job runs alone in shared mode.
    with authority.held(Job(DECLARED, "solo", "cmd")) as lease:
        lease.exit_status = 0
        seen.append(lease)
    # Then: lease and log both record mode=shared, slot=1, overlapped=False.
    assert seen[0].mode == "shared" and seen[0].slot == 1 and seen[0].overlapped is False
    entry = json.loads(authority.log.read_text(encoding="utf-8").strip())
    assert (entry["mode"], entry["slot"], entry["overlapped"]) == ("shared", 1, False)


def test_should_defer_solo_rerun_after_overlap_when_memory_is_below_floor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an overlapping failure whose exclusive solo rerun faces MemAvailable=0 until recovery.
    monkeypatch.setenv("KAMERTON_SIDE_BY_SIDE_COMMANDS", "2")
    monkeypatch.setenv(gpu_slots.MEMORY_RESERVE_SWITCH, "1")
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    lock = shared_lock(tmp_path)
    _, priority_dir = gpu_slots.slot_directories(lock)
    h1_ready, r2_failed, solo_ran = (
        tmp_path / "h1.ready",
        tmp_path / "r2.failed",
        tmp_path / "solo.ran",
    )
    release_mem = threading.Event()
    low_probes = [0]
    floor_bytes, above_floor_bytes = 1024, 2048

    def read_mem() -> int:
        if r2_failed.exists() and not release_mem.is_set():
            low_probes[0] += 1
            return 0
        return above_floor_bytes

    authority = GpuAuthority(
        lock,
        poll_seconds=POLL_SECONDS,
        max_slots=_MAX_TWO,
        memory_reserve_bytes=lambda: floor_bytes,
        read_mem_available_bytes=read_mem,
    )
    r1_argv = (sys.executable, "-c", OVERLAP_HOLDER_SCRIPT, str(h1_ready), str(r2_failed))
    r2_argv = (
        sys.executable,
        "-c",
        OVERLAP_FLAKY_SCRIPT,
        str(h1_ready),
        str(r2_failed),
        str(solo_ran),
    )
    components, options = overlap_pair_components(authority, r1_argv, r2_argv)
    logs = tmp_path / "logs-solo-mem"
    logs.mkdir()
    result: list[tuple[bool, list[dict[str, object]]]] = []
    runner = threading.Thread(
        target=lambda: result.append(
            native_rows.run_rows(Registry.load(ROOT), components, options, {}, logs)
        ),
        daemon=True,
    )
    # When: overlap triggers solo rerun while memory drops to 0.
    runner.start()
    wait_until(lambda: low_probes[0] >= 1 and gpu_slots.has_live_exclusive_marker(priority_dir))
    time.sleep(_SETTLE_SECONDS)
    assert not solo_ran.exists()
    cfg = gpu_slots.SharedAdmissionConfig(
        max_slots=_MAX_TWO,
        read_available=lambda: above_floor_bytes,
        reserve_bytes=lambda: floor_bytes,
    )
    assert gpu_slots.try_claim_shared_slot(lock, cfg, {"job": "blocked"}) == (
        None,
        "exclusive_drain",
    )
    # And When: memory recovers.
    release_mem.set()
    runner.join(timeout=PATIENCE_SECONDS)
    # Then: solo rerun executes, passes, and records recovery cleanly.
    assert len(result) == 1 and result[0][0] is True and solo_ran.exists() and is_free(lock)
    by_comp = {entry["component"]: entry for entry in result[0][1]}
    assert by_comp["cpp_kokkos"]["overlap_failure_recovered_solo"] is True
