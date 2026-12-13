"""Cross-process lane locks, turnstile anti-starvation, 3-phase GPU handoff, and SIGKILL safety."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from pathlib import Path

import pytest
from kamerton_build import execution, native_rows
from kamerton_build.gpu_authority import (
    DECLARED,
    FREE,
    GpuAuthority,
    GpuPlan,
    GpuWaitCancelledError,
    Job,
)
from kamerton_build.registry import BuildError, Registry
from kamerton_quality import (
    gate_execution,
    gate_registry,
    integrated_gpu_authority,
    lane_locks,
    machine_concurrency,
    resource_classification,
)
from kamerton_quality.gate_registry import APPROVED_BUDGETS, GateRecording, QualityComponent

pytestmark = pytest.mark.timing

ROOT = Path(__file__).resolve().parents[4]
MIB = 1024 * 1024
RESERVE_BYTES = 16 * 1024 * MIB
ABOVE_RESERVE_BYTES = 40 * 1024 * MIB
POLL_SECONDS = 0.01
WAIT_TIMEOUT_SECONDS = 5.0
HOLD_SECONDS = 0.12
TWO_LANES = 2
THREE_LANES = 3
WORLD_RW_MODE = 0o666
RESTRICTIVE_UMASK = 0o022
MODE_MASK = 0o777
LEASE_LIMIT_SECONDS = 30.0
_LANES_PROBE = (
    "import fcntl, json, os, pathlib, sys\n"
    "path = pathlib.Path(sys.argv[1])\n"
    "def blocked(mode):\n"
    "    fd = os.open(path, os.O_RDWR)\n"
    "    try:\n"
    "        try:\n"
    "            fcntl.flock(fd, mode | fcntl.LOCK_NB)\n"
    "            fcntl.flock(fd, fcntl.LOCK_UN)\n"
    "            return False\n"
    "        except BlockingIOError:\n"
    "            return True\n"
    "    finally:\n"
    "        os.close(fd)\n"
    "out = {'sh_blocked': blocked(fcntl.LOCK_SH), 'ex_blocked': blocked(fcntl.LOCK_EX)}\n"
    "pathlib.Path(sys.argv[2]).write_text(json.dumps(out), encoding='utf-8')\n"
)


def _lock_is_blocked(lock_path: Path, lock_mode: int) -> bool:
    descriptor = os.open(lock_path, os.O_RDWR)
    try:
        try:
            fcntl.flock(descriptor, lock_mode | fcntl.LOCK_NB)
            fcntl.flock(descriptor, fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
    finally:
        os.close(descriptor)


def _touch_argv(target: Path, *extra: str) -> tuple[str, ...]:
    return (
        sys.executable,
        "-c",
        "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()",
        str(target),
        *extra,
    )


def _coordinator(lock_path: Path) -> machine_concurrency.LaneCoordinator:
    return machine_concurrency.LaneCoordinator(
        memory_gate=machine_concurrency.MemoryGate(
            reserve_bytes=RESERVE_BYTES,
            read_available=lambda: ABOVE_RESERVE_BYTES,
            poll_seconds=POLL_SECONDS,
        ),
        lock_path=lock_path,
    )


def _run_with_coordinator(
    coordinator: machine_concurrency.LaneCoordinator,
    components: tuple[QualityComponent, ...],
    execute: Callable[[gate_execution.GateRow], Mapping[str, object]],
) -> bool:
    with machine_concurrency.using_coordinator(coordinator):
        return gate_execution.run_families(components, execute)


def _run_registered(
    plan: GpuPlan,
    coordinator: machine_concurrency.LaneCoordinator,
    components: tuple[QualityComponent, ...],
    logs: Path,
    outcome: list[bool],
) -> None:
    with (
        integrated_gpu_authority.using_plan(plan),
        machine_concurrency.using_coordinator(coordinator),
    ):
        outcome.append(
            gate_registry.run_registered_gates(
                ROOT, components, comparison_ref="main", recording=GateRecording(logs)
            )
        )


def test_should_chmod_world_writable_refuse_symlink_and_prevent_writer_starvation_when_locking(
    tmp_path: Path,
) -> None:
    # Given: a fresh turnstile+lanes lock under umask 0022, a symlink lock, and an active reader.
    lanes_lock = lane_locks.lanes_lock_path(tmp_path / "gpu.lock")
    turnstile = lane_locks.turnstile_lock_path(lanes_lock)
    cross_lock = lane_locks.CrossProcessLaneLock(lanes_lock)
    symlink_lock = tmp_path / "link.lanes"
    target = tmp_path / "real.lock"
    target.touch()
    symlink_lock.symlink_to(target)
    previous_umask = os.umask(RESTRICTIVE_UMASK)
    writer_entered = threading.Event()
    writer_done = threading.Event()
    try:
        # When: reader 1 holds .lanes, a writer arrives on .turnstile, and reader 2 tries to enter.
        with cross_lock.acquire(exclusive=False):
            lanes_mode = lanes_lock.stat().st_mode & MODE_MASK
            turnstile_mode = turnstile.stat().st_mode & MODE_MASK

            def run_writer() -> None:
                with cross_lock.acquire(exclusive=True):
                    writer_entered.set()
                writer_done.set()

            writer = threading.Thread(target=run_writer, daemon=True)
            writer.start()
            deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
            while not _lock_is_blocked(turnstile, fcntl.LOCK_EX) and time.monotonic() < deadline:
                time.sleep(POLL_SECONDS)
            with cross_lock.try_shared() as reader2_cut_in:
                pass
            writer_waited_on_reader1 = not writer_entered.is_set()
        writer.join(timeout=WAIT_TIMEOUT_SECONDS)
        with (
            pytest.raises(BuildError),
            lane_locks.CrossProcessLaneLock(symlink_lock).acquire(exclusive=False),
        ):
            pass
    finally:
        os.umask(previous_umask)
    # Then: both files are 0o666, symlinks refuse, reader 2 cannot starve the waiting writer.
    assert lanes_mode == WORLD_RW_MODE and turnstile_mode == WORLD_RW_MODE
    assert writer_waited_on_reader1 is True and reader2_cut_in is False
    assert writer_done.is_set() and not writer.is_alive()


def test_should_enforce_cross_process_timing_exclusion_when_gpu_authority_is_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: KAMERTON_GPU_AUTHORITY and KAMERTON_LANES_LOCK unset under an isolated TMPDIR.
    monkeypatch.delenv("KAMERTON_GPU_AUTHORITY", raising=False)
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, str(TWO_LANES))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    monkeypatch.setenv(lane_locks.LANES_LOCK_SETTING, "relative.lanes")
    with pytest.raises(BuildError, match=lane_locks.LANES_LOCK_SETTING):
        lane_locks.default_lanes_lock_path(None)
    monkeypatch.delenv(lane_locks.LANES_LOCK_SETTING, raising=False)
    fallback_tmp = tmp_path / "fallback-tmp"
    fallback_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(fallback_tmp))
    monkeypatch.setattr(tempfile, "tempdir", None)
    isolated_lanes = lane_locks.default_lanes_lock_path(None)
    assert isolated_lanes == fallback_tmp / "kamerton-lanes" / "machine.lanes"
    assert isolated_lanes.parent.is_dir()
    coordinator = machine_concurrency.default_coordinator(None)
    assert coordinator.lock_path == isolated_lanes
    timing_argv = (".venv/bin/python", "-m", "pytest", "-m", "timing", "tools/benchmark-tui/tests")
    normal_argv = (".venv/bin/python", "-m", "pytest", "-m", "not timing", "tools/quality/tests")
    intervals: dict[str, tuple[float, float]] = {}
    guard = threading.Lock()
    timing_entered, timing_release = threading.Event(), threading.Event()

    def run_body(row: gate_execution.GateRow) -> int:
        start = time.monotonic()
        if row.component.component_id == "benchmark_tui":
            timing_entered.set()
            timing_release.wait(WAIT_TIMEOUT_SECONDS)
        else:
            time.sleep(HOLD_SECONDS)
        end = time.monotonic()
        with guard:
            intervals[row.component.component_id] = (start, end)
        return 0

    def execute(row: gate_execution.GateRow) -> dict[str, object]:
        code = integrated_gpu_authority.run_gate_row(row, lambda: run_body(row))
        return {"status": "passed", "observed_exit": code}

    components = (
        QualityComponent(
            "benchmark_tui",
            "interpreted",
            Path("tools/benchmark-tui"),
            {"test": (timing_argv,)},
            APPROVED_BUDGETS,
        ),
        QualityComponent(
            "canonical_reference",
            "interpreted",
            Path("canonical-reference"),
            {"test": (normal_argv,)},
            APPROVED_BUDGETS,
        ),
    )
    outcome: list[bool] = []
    worker = threading.Thread(
        target=lambda: outcome.append(_run_with_coordinator(coordinator, components, execute)),
        daemon=True,
    )
    # When: both families run without KAMERTON_GPU_AUTHORITY and an external probe checks .lanes.
    worker.start()
    try:
        assert timing_entered.wait(WAIT_TIMEOUT_SECONDS)
        blocked_externally = _lock_is_blocked(isolated_lanes, fcntl.LOCK_SH)
    finally:
        timing_release.set()
    worker.join(timeout=WAIT_TIMEOUT_SECONDS)
    # Then: timing ran exclusively in-process and cross-process even without GPU authority.
    assert not worker.is_alive() and outcome == [True] and blocked_externally is True
    t_start, t_end = intervals["benchmark_tui"]
    n_start, n_end = intervals["canonical_reference"]
    assert t_end <= n_start or n_end <= t_start


def test_should_not_stall_cpu_or_timing_lanes_while_gpu_gate_waits_for_gpu_lock_when_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: held gpu.lock, 3 side-by-side lanes, and GPU + timing + FREE CPU gate families.
    monkeypatch.setenv(resource_classification.SIDE_BY_SIDE_SETTING, str(THREE_LANES))
    monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    lanes_lock = lane_locks.lanes_lock_path(gpu_lock)
    cpu_done, timing_done, gpu_done = tmp_path / "c.ok", tmp_path / "t.ok", tmp_path / "g.ok"
    cpu_argv, gpu_argv = _touch_argv(cpu_done), _touch_argv(gpu_done)
    timing_argv = _touch_argv(timing_done, "-m", "timing")
    components = (
        QualityComponent(
            "cpp_hip", "compiled", Path("src/cpp/hip"), {"test": (gpu_argv,)}, APPROVED_BUDGETS
        ),
        QualityComponent(
            "benchmark_tui",
            "interpreted",
            Path("tools/benchmark-tui"),
            {"test": (timing_argv,)},
            APPROVED_BUDGETS,
        ),
        QualityComponent(
            "canonical_reference",
            "interpreted",
            Path("tools/quality"),
            {"lint": (cpu_argv,)},
            APPROVED_BUDGETS,
        ),
    )
    plan = GpuPlan(
        GpuAuthority(gpu_lock, time_limit_seconds=LEASE_LIMIT_SECONDS, poll_seconds=POLL_SECONDS),
        {
            ("benchmark_tui", "test"): {timing_argv: FREE},
            ("canonical_reference", "lint"): {cpu_argv: FREE},
        },
    )
    coordinator = _coordinator(lanes_lock)
    logs = tmp_path / "logs1"
    logs.mkdir()
    holder = os.open(gpu_lock, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    outcome: list[bool] = []
    worker = threading.Thread(
        target=lambda: _run_registered(plan, coordinator, components, logs, outcome), daemon=True
    )
    try:
        # When: all 3 families run while gpu.lock stays held by another descriptor.
        worker.start()
        deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
        while time.monotonic() < deadline:
            if (
                cpu_done.exists()
                and timing_done.exists()
                and not coordinator.memory_gate._active_admissions
                and lanes_lock.exists()
                and not _lock_is_blocked(lanes_lock, fcntl.LOCK_EX)
            ):
                break
            time.sleep(POLL_SECONDS)
        phase1_ok = (
            cpu_done.exists()
            and timing_done.exists()
            and not gpu_done.exists()
            and not coordinator.memory_gate._active_admissions
            and not _lock_is_blocked(lanes_lock, fcntl.LOCK_EX)
        )
    finally:
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    worker.join(timeout=WAIT_TIMEOUT_SECONDS)
    # Then: CPU and timing finished unblocked, .lanes/memory stayed free, and GPU ran after.
    assert phase1_ok and not worker.is_alive() and outcome == [True] and gpu_done.exists()


def test_should_not_hold_gpu_lock_while_gpu_gate_waits_for_timing_lock_when_active(
    tmp_path: Path,
) -> None:
    # Given: an external timing holder on .lanes LOCK_EX and a GPU gate under an active plan.
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    lanes_lock = lane_locks.lanes_lock_path(gpu_lock)
    gpu_done = tmp_path / "g2.ok"
    gpu_argv = _touch_argv(gpu_done)
    gpu_comp = (
        QualityComponent(
            "cpp_hip", "compiled", Path("src/cpp/hip"), {"test": (gpu_argv,)}, APPROVED_BUDGETS
        ),
    )
    plan = GpuPlan(
        GpuAuthority(gpu_lock, time_limit_seconds=LEASE_LIMIT_SECONDS, poll_seconds=POLL_SECONDS),
        {},
    )
    coordinator = _coordinator(lanes_lock)
    logs = tmp_path / "logs2"
    logs.mkdir()
    outcome: list[bool] = []
    cross_holder = lane_locks.CrossProcessLaneLock(lanes_lock)
    worker = threading.Thread(
        target=lambda: _run_registered(plan, coordinator, gpu_comp, logs, outcome), daemon=True
    )
    # When: the GPU gate runs while .lanes is held LOCK_EX by an external timing job.
    with cross_holder.acquire(exclusive=True):
        worker.start()
        time.sleep(HOLD_SECONDS)
        gpu_lock_stayed_free = not _lock_is_blocked(gpu_lock, fcntl.LOCK_EX)
        gpu_waited_on_lanes = not gpu_done.exists()
    worker.join(timeout=WAIT_TIMEOUT_SECONDS)
    # Then: gpu.lock stayed free while waiting on .lanes, GPU ran after, and cycles refuse.
    assert gpu_lock_stayed_free and gpu_waited_on_lanes and outcome == [True] and gpu_done.exists()
    with pytest.raises(BuildError, match="must not require the GPU lock"):
        integrated_gpu_authority._run_job(
            plan,
            Job(DECLARED, "bad:timing", "gpu"),
            lambda: 0,
            lambda code: code,
            integrated_gpu_authority._JobControl(exclusive=True),
        )


def test_should_acquire_lanes_lock_for_scoped_native_rows_when_gpu_plan_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a scoped native_rows run with options.gpu on a timing row and a normal FREE row.
    monkeypatch.delenv(lane_locks.LANES_LOCK_SETTING, raising=False)
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    lanes_lock = lane_locks.lanes_lock_path(gpu_lock)
    monkeypatch.setenv(machine_concurrency.MEMORY_RESERVE_SETTING, "1")
    timing_out, normal_out = tmp_path / "timing-probe.json", tmp_path / "normal-probe.json"
    timing_argv = (
        sys.executable,
        "-c",
        _LANES_PROBE,
        str(lanes_lock),
        str(timing_out),
        "-m",
        "timing",
    )
    normal_argv = (sys.executable, "-c", _LANES_PROBE, str(lanes_lock), str(normal_out))
    timing_comp = QualityComponent(
        "benchmark_tui",
        "interpreted",
        Path("tools/benchmark-tui"),
        {"test": (timing_argv,)},
        APPROVED_BUDGETS,
    )
    normal_comp = QualityComponent(
        "canonical_reference",
        "interpreted",
        Path("tools/quality"),
        {"lint": (normal_argv,)},
        APPROVED_BUDGETS,
    )
    plan = GpuPlan(
        GpuAuthority(gpu_lock, time_limit_seconds=LEASE_LIMIT_SECONDS, poll_seconds=POLL_SECONDS),
        {
            ("benchmark_tui", "test"): {timing_argv: FREE},
            ("canonical_reference", "lint"): {normal_argv: FREE},
        },
    )
    options = execution.NativeOptions(comparison_ref="main", gpu=plan)
    logs = tmp_path / "native-logs"
    logs.mkdir()
    # When: scoped native_rows.run_rows executes each row with options.gpu set.
    passed_t, _ = native_rows.run_rows(Registry.load(ROOT), [timing_comp], options, {}, logs)
    passed_n, _ = native_rows.run_rows(Registry.load(ROOT), [normal_comp], options, {}, logs)
    # Then: timing held LOCK_EX on .lanes (blocks LOCK_SH) and normal held LOCK_SH (blocks LOCK_EX).
    assert passed_t is True and passed_n is True
    assert json.loads(timing_out.read_text(encoding="utf-8")) == {
        "sh_blocked": True,
        "ex_blocked": True,
    }
    assert json.loads(normal_out.read_text(encoding="utf-8")) == {
        "sh_blocked": False,
        "ex_blocked": True,
    }


def test_should_reap_timing_child_and_release_lock_after_exit_when_verifier_is_sigkilled(
    tmp_path: Path,
) -> None:
    # Given: a verifier process holding exclusive .lanes and running a supervised sleeping child.
    lanes_lock = tmp_path / "sigkill.lanes"
    child_pid_file = tmp_path / "child.pid"
    child_code = (
        "import os, pathlib, sys, time; p = pathlib.Path(sys.argv[1]); "
        "t = p.with_suffix('.tmp'); t.write_text(str(os.getpid()), encoding='ascii'); "
        "t.replace(p); time.sleep(30)"
    )
    verifier_code = (
        "import pathlib, sys\n"
        "from kamerton_quality import execution_resources, lane_locks\n"
        "lock = lane_locks.CrossProcessLaneLock(pathlib.Path(sys.argv[1]))\n"
        "with lock.acquire(exclusive=True):\n"
        "    execution_resources.run_forwarded("
        "[sys.executable, '-c', sys.argv[2], sys.argv[3]], "
        "cwd=pathlib.Path(sys.argv[4]), env={})\n"
    )
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(ROOT / folder)
            for folder in ("tools/quality/src", "tools/test-harness/src", "canonical-reference/src")
        ),
    }
    verifier = subprocess.Popen(
        [
            sys.executable,
            "-c",
            verifier_code,
            str(lanes_lock),
            child_code,
            str(child_pid_file),
            str(ROOT),
        ],
        cwd=ROOT,
        env=env,
    )
    child_pid: int | None = None
    try:
        # When: the timing child is live under .lanes LOCK_EX and the verifier receives SIGKILL.
        deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(POLL_SECONDS)
        assert child_pid_file.exists(), "timing child never started"
        child_pid = int(child_pid_file.read_text(encoding="ascii").strip())
        assert _lock_is_blocked(lanes_lock, fcntl.LOCK_SH)
        os.kill(verifier.pid, signal.SIGKILL)
        verifier.wait(timeout=WAIT_TIMEOUT_SECONDS)
        deadline = time.monotonic() + WAIT_TIMEOUT_SECONDS
        child_alive = True
        lock_released = False
        while time.monotonic() < deadline:
            if child_alive:
                try:
                    os.kill(child_pid, 0)
                except ProcessLookupError:
                    child_alive = False
            if not child_alive and not _lock_is_blocked(lanes_lock, fcntl.LOCK_EX):
                lock_released = True
                break
            time.sleep(POLL_SECONDS)
    finally:
        if verifier.poll() is None:
            verifier.kill()
            verifier.wait(timeout=WAIT_TIMEOUT_SECONDS)
        if child_pid is not None:
            with suppress(ProcessLookupError):
                os.kill(child_pid, signal.SIGKILL)
    # Then: the supervisor reaps the timing child on parent SIGKILL and .lanes releases after exit.
    assert child_alive is False and lock_released is True


def test_should_close_lane_descriptor_when_shared_wait_is_cancelled(tmp_path: Path) -> None:
    # Given: .lanes held LOCK_EX directly (turnstile free) and a soon-triggered cancellation.
    lanes_lock = tmp_path / "cancel.lanes"
    lanes_lock.touch()
    cross_lock = lane_locks.CrossProcessLaneLock(lanes_lock)
    holder = os.open(lanes_lock, os.O_RDWR)
    fcntl.flock(holder, fcntl.LOCK_EX)
    cancel = threading.Event()
    timer = threading.Timer(HOLD_SECONDS / 2, cancel.set)
    open_before = {entry.name for entry in Path("/proc/self/fd").iterdir()}
    try:
        # When: _acquire_shared opens lock_fd and is cancelled while waiting for LOCK_SH.
        timer.start()
        with (
            pytest.raises(GpuWaitCancelledError),
            cross_lock.acquire(exclusive=False, cancel=cancel),
        ):
            pass
    finally:
        timer.cancel()
        fcntl.flock(holder, fcntl.LOCK_UN)
        os.close(holder)
    open_after = {entry.name for entry in Path("/proc/self/fd").iterdir()}
    # Then: neither turnstile_fd nor lock_fd leaks across the cancelled wait.
    assert open_after <= open_before
