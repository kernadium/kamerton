"""Two-process private-lock controls proving real machine-wide GPU exclusivity."""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from kamerton_benchmark.hardware_limits import acquisition
from kamerton_benchmark.hardware_limits.acquisition import resource_guard
from kamerton_benchmark.jsonio import BenchmarkError, require_array
from kamerton_benchmark.machine.exclusive_gpu import (
    EXCLUSIVE_GPU_ERROR_CODE,
    EXCLUSIVE_GPU_MODE,
    GPU_AUTHORITY_ENV,
    GPU_RUN_MODE_ENV,
    GPU_SLOT_ENV,
    exclusive_gpu_lease,
    require_exclusive_gpu_access,
)
from kamerton_benchmark.machine.measurement_fitness import (
    diagnostic_environment,
    observe_kfd_clients,
)
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.soak import (
    SoakPaths,
    SoakSettings,
    run_soak_session,
    sample_soak_sensors,
    soak_route_spec,
)
from kamerton_benchmark.supervision.process_supervision import UtilizationSampler
from soak.soak_fake_engine_support import REPO_ROOT, write_fake_engine

from measurement.test_exclusive_gpu_access import (
    _build_fake_sys_and_proc,
    _gpu_acquisition_plan,
    _StubSoakDriver,
)

_EXPECTED_SHIPPING_ROUTES = 19
_POLL_TIMEOUT_SECONDS = float(LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS)
_BLOCK_OBSERVATION_SECONDS = 0.25
_LEASE_TIMEOUT_SECONDS = 0.15

_LOCK_HOLDER_SCRIPT = (
    "import fcntl, os, sys, time; from pathlib import Path\n"
    "lock_p, ready_p, rel_p = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])\n"
    "fd = os.open(lock_p, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)\n"
    'fcntl.flock(fd, fcntl.LOCK_SH if sys.argv[4] == "shared" else fcntl.LOCK_EX)\n'
    'ready_p.write_text(str(os.getpid()), encoding="ascii")\n'
    "deadline = time.monotonic() + 30.0\n"
    "while not rel_p.exists() and time.monotonic() < deadline: time.sleep(0.02)\n"
    "os.close(fd)\n"
)

_GATED_ENGINE_PREAMBLE = (
    'if os.environ.get("SOAK_GATE_STARTED") and len(sys.argv) > 1 and sys.argv[1] == "init":\n'
    '    Path(os.environ["SOAK_GATE_STARTED"]).write_text(str(os.getpid()), encoding="ascii")\n'
    '    _rel, _dl = Path(os.environ["SOAK_GATE_RELEASE"]), time.monotonic() + 30.0\n'
    "    while not _rel.exists() and time.monotonic() < _dl: time.sleep(0.02)\n"
)

_SOAK_CLI_HARNESS_SCRIPT = (
    "import sys; from functools import partial; from pathlib import Path\n"
    "from kamerton_benchmark.soak import __main__ as soak_cli, engine_driver\n"
    "from soak.soak_fake_engine_support import fake_launch\n"
    "script = Path(sys.argv[1])\n"
    "now_ns = [1_000_000_000]\n"
    "def _tick() -> int:\n"
    "    now_ns[0] += 1_000_000_000\n"
    "    return now_ns[0]\n"
    "engine_driver.resolve_route_launch = lambda *_a, **_kw: fake_launch(script)\n"
    "soak_cli.run_soak_session = partial(soak_cli.run_soak_session, clock_ns=_tick)\n"
    "raise SystemExit(soak_cli.main(sys.argv[2:]))\n"
)

_READER_CHECK_SCRIPT = (
    "from kamerton_benchmark.machine.exclusive_gpu import require_exclusive_gpu_access\n"
    'require_exclusive_gpu_access("child-reader-probe")\n'
)


def _clean_env(**extra: str) -> dict[str, str]:
    env = {
        key: val
        for key, val in os.environ.items()
        if key not in {GPU_AUTHORITY_ENV, GPU_RUN_MODE_ENV, GPU_SLOT_ENV}
    }
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(REPO_ROOT / "tools/test-harness/src"),
            str(REPO_ROOT / "tools/test-harness/tests"),
            str(REPO_ROOT / "canonical-reference/src"),
        ]
    )
    env.update(extra)
    return env


def _wait_until(predicate_path: Path, *, timeout: float = _POLL_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate_path.exists():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {predicate_path}")


def _wait_for_drain_marker(priority_dir: Path, expected_pid: int) -> dict[str, object]:
    deadline = time.monotonic() + _POLL_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        for entry in sorted(priority_dir.glob("exclusive-*.json")):
            with suppress(OSError, ValueError):
                payload = json.loads(entry.read_text(encoding="utf-8"))
                if isinstance(payload, dict) and payload.get("pid") == expected_pid:
                    return payload
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for drain marker for pid {expected_pid}")


def _can_acquire_shared_lock(lock_path: Path) -> bool:
    fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    finally:
        os.close(fd)


def _write_gated_fake_engine(root: Path) -> Path:
    return write_fake_engine(root / "gated_fake_engine", preamble=_GATED_ENGINE_PREAMBLE)


def _soak_args(work_dir: Path, output_path: Path, *, gpu_lock: Path | None = None) -> list[str]:
    args = [
        "--repository-root",
        str(REPO_ROOT),
        "--engine",
        "dotnet_educational",
        "--backend",
        "cpu_scalar",
        "--work-dir",
        str(work_dir),
        "--output",
        str(output_path),
        "--warmup-seconds",
        "1",
        "--measured-seconds",
        "45",
        "--minute-interval-seconds",
        "1",
    ]
    if gpu_lock is not None:
        args.extend(["--gpu-lock", str(gpu_lock)])
    return args


def _run_soak_cli(
    fake_engine: Path, cli_args: Sequence[str], *, env: dict[str, str], pass_fds: Sequence[int] = ()
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _SOAK_CLI_HARNESS_SCRIPT, str(fake_engine), *cli_args],
        env=env,
        pass_fds=pass_fds,
        capture_output=True,
        text=True,
        timeout=_POLL_TIMEOUT_SECONDS,
        check=False,
    )


@contextmanager
def _open_locked(lock_path: Path, mode: int) -> Iterator[int]:
    fd = os.open(lock_path, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, mode)
        yield fd
    finally:
        os.close(fd)


@contextmanager
def _running_lock_holder(lock_path: Path, root: Path, mode: str) -> Iterator[Path]:
    ready, release = root / f"{mode}.ready", root / f"{mode}.release"
    proc = subprocess.Popen(
        [sys.executable, "-c", _LOCK_HOLDER_SCRIPT, str(lock_path), str(ready), str(release), mode],
        env=_clean_env(),
    )
    try:
        _wait_until(ready)
        yield release
    finally:
        release.write_text("go", encoding="ascii")
        try:
            proc.wait(timeout=_POLL_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest.mark.parametrize(
    "pass_via_flag",
    [pytest.param(False, id="via-authority-env"), pytest.param(True, id="via-gpu-lock-flag")],
)
def test_should_block_unwrapped_soak_cli_when_another_process_holds_shared_lock(
    tmp_path: Path, pass_via_flag: bool
) -> None:
    # Given: Process 1 holding flock(LOCK_SH) on a private gpu.lock and an unwrapped soak CLI child
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    fake_engine = _write_gated_fake_engine(tmp_path)
    started, release_engine = tmp_path / "engine.started", tmp_path / "engine.release"
    work_dir, output_path = tmp_path / "soak-work", tmp_path / "soak-report.json"
    extra_env = {"SOAK_GATE_STARTED": str(started), "SOAK_GATE_RELEASE": str(release_engine)}
    if not pass_via_flag:
        extra_env[GPU_AUTHORITY_ENV] = str(gpu_lock)
    cli_args = _soak_args(work_dir, output_path, gpu_lock=gpu_lock if pass_via_flag else None)

    # When: Process 2 runs with mode/slot env unset while Process 1 holds then releases LOCK_SH
    soak_proc: subprocess.Popen[str] | None = None
    try:
        with _running_lock_holder(gpu_lock, tmp_path, "shared") as release_shared:
            soak_proc = subprocess.Popen(
                [sys.executable, "-c", _SOAK_CLI_HARNESS_SCRIPT, str(fake_engine), *cli_args],
                env=_clean_env(**extra_env),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            marker = _wait_for_drain_marker(tmp_path / "gpu-priority", soak_proc.pid)
            time.sleep(_BLOCK_OBSERVATION_SECONDS)
            blocked_before_release = (
                soak_proc.poll() is None
                and not started.exists()
                and not (work_dir / "init").exists()
            )
            release_shared.write_text("release", encoding="ascii")
        _wait_until(started)
        markers_during_run = list((tmp_path / "gpu-priority").glob("exclusive-*.json"))
        shared_blocked_during_run = not _can_acquire_shared_lock(gpu_lock)
        release_engine.write_text("go", encoding="ascii")
        assert soak_proc is not None
        _stdout, stderr = soak_proc.communicate(timeout=_POLL_TIMEOUT_SECONDS)
        soak_rc = soak_proc.returncode
    finally:
        release_engine.write_text("go", encoding="ascii")
        if soak_proc is not None and soak_proc.poll() is None:
            soak_proc.kill()
            soak_proc.wait()

    # Then: Process 2 waited behind a drain marker, held LOCK_EX exclusively, and exited cleanly
    assert isinstance(marker.get("starttime"), int) and marker.get("host")
    assert blocked_before_release is True and markers_during_run == []
    assert shared_blocked_during_run is True and soak_rc == 0, stderr
    assert json.loads(output_path.read_bytes())["status"] == "passed"
    assert _can_acquire_shared_lock(gpu_lock) is True


def test_should_refuse_unrelated_exclusive_lock_when_no_authority_inode_matches(
    tmp_path: Path,
) -> None:
    # Given: an unrelated regular file locked with flock(LOCK_EX) and a separate gpu.lock
    unrelated_lock, gpu_lock = tmp_path / "unrelated-log.lock", tmp_path / "gpu.lock"
    unrelated_lock.touch()
    gpu_lock.touch()
    fake_engine = _write_gated_fake_engine(tmp_path)
    started = tmp_path / "unrelated.started"
    base_args = _soak_args(tmp_path / "work", tmp_path / "report.json")
    flag_args = _soak_args(tmp_path / "w-flag", tmp_path / "r-flag.json", gpu_lock=gpu_lock)

    # When: holding LOCK_EX on the unrelated file across CLI, lease, and reader verification
    with _open_locked(unrelated_lock, fcntl.LOCK_EX) as unrelated_fd:
        with pytest.raises(BenchmarkError) as reader_err:
            require_exclusive_gpu_access("probe", environ={GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE})
        with (
            pytest.raises(BenchmarkError) as lease_err,
            exclusive_gpu_lease("probe", environ={GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}),
        ):
            pass
        ex_env = _clean_env(
            SOAK_GATE_STARTED=str(started), **{GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}
        )
        cli_runs = [
            _run_soak_cli(fake_engine, base_args, env=ex_env, pass_fds=(unrelated_fd,)),
            _run_soak_cli(
                fake_engine,
                base_args,
                env=_clean_env(SOAK_GATE_STARTED=str(started)),
                pass_fds=(unrelated_fd,),
            ),
            _run_soak_cli(fake_engine, flag_args, env=ex_env, pass_fds=(unrelated_fd,)),
        ]

    # Then: an unrelated write lock never counts as GPU authority ownership anywhere
    assert reader_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert lease_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert all(
        proc.returncode != 0 and EXCLUSIVE_GPU_ERROR_CODE in proc.stderr for proc in cli_runs
    )
    assert not started.exists()


def test_should_refuse_parent_only_exclusive_lock_when_descriptor_is_not_inherited(
    tmp_path: Path,
) -> None:
    # Given: a parent holding flock(LOCK_EX) on private gpu.lock with FD_CLOEXEC (not passed)
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    fake_engine = _write_gated_fake_engine(tmp_path)
    started = tmp_path / "parent-only.started"
    env_args = _soak_args(tmp_path / "w-env", tmp_path / "r-env.json")
    flag_args = _soak_args(tmp_path / "w-flag", tmp_path / "r-flag.json", gpu_lock=gpu_lock)

    # When: children invoke soak CLI and guarded readers without inheriting the lock descriptor
    with _open_locked(gpu_lock, fcntl.LOCK_EX):
        cases = [
            (env_args, {GPU_AUTHORITY_ENV: str(gpu_lock)}),
            (env_args, {GPU_AUTHORITY_ENV: str(gpu_lock), GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}),
            (flag_args, {}),
            (flag_args, {GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}),
        ]
        child_runs = [
            _run_soak_cli(
                fake_engine, args, env=_clean_env(SOAK_GATE_STARTED=str(started), **extra)
            )
            for args, extra in cases
        ]
        child_runs.append(
            subprocess.run(
                [sys.executable, "-c", _READER_CHECK_SCRIPT],
                env=_clean_env(**{GPU_AUTHORITY_ENV: str(gpu_lock)}),
                capture_output=True,
                text=True,
                timeout=_POLL_TIMEOUT_SECONDS,
                check=False,
            )
        )

    # Then: every child refuses parent-only ownership immediately without deadlocking or starting
    for proc in child_runs:
        assert proc.returncode != 0
        assert EXCLUSIVE_GPU_ERROR_CODE in proc.stderr
        assert "without passing the descriptor" in proc.stderr
    assert not started.exists()


def test_should_retain_matched_inherited_lock_and_refuse_shared_when_descriptors_are_inherited(
    tmp_path: Path,
) -> None:
    # Given: a matched inherited LOCK_EX descriptor vs inherited shared-slot LOCK_SH + slot-1.lock
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    slot_lock = tmp_path / "gpu-slots" / "slot-1.lock"
    slot_lock.parent.mkdir()
    slot_lock.touch()
    fake_engine = _write_gated_fake_engine(tmp_path)
    started, release_engine = tmp_path / "inh.started", tmp_path / "inh.release"
    report_path = tmp_path / "r-inh.json"

    # When: child inherits matched LOCK_EX (parent closes mid-run) vs inherited LOCK_SH + slot-1
    ex_fd = os.open(gpu_lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    ex_closed = False
    soak_proc: subprocess.Popen[str] | None = None
    try:
        fcntl.flock(ex_fd, fcntl.LOCK_EX)
        soak_proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _SOAK_CLI_HARNESS_SCRIPT,
                str(fake_engine),
                *_soak_args(tmp_path / "w-inh", report_path, gpu_lock=gpu_lock),
            ],
            env=_clean_env(
                SOAK_GATE_STARTED=str(started),
                SOAK_GATE_RELEASE=str(release_engine),
                **{GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE},
            ),
            pass_fds=(ex_fd,),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        _wait_until(started)
        os.close(ex_fd)
        ex_closed = True
        locked_after_parent_close = not _can_acquire_shared_lock(gpu_lock)
        release_engine.write_text("go", encoding="ascii")
        _stdout, inh_stderr = soak_proc.communicate(timeout=_POLL_TIMEOUT_SECONDS)
        inh_rc = soak_proc.returncode
    finally:
        release_engine.write_text("go", encoding="ascii")
        if not ex_closed:
            os.close(ex_fd)
        if soak_proc is not None and soak_proc.poll() is None:
            soak_proc.kill()
            soak_proc.wait()

    with (
        _open_locked(gpu_lock, fcntl.LOCK_SH) as sh_fd,
        _open_locked(slot_lock, fcntl.LOCK_EX) as slot_fd,
    ):
        shared_runs = [
            _run_soak_cli(
                fake_engine,
                _soak_args(tmp_path / "w-sh", tmp_path / "r-sh.json", gpu_lock=gpu_lock),
                env=_clean_env(),
                pass_fds=(sh_fd, slot_fd),
            ),
            _run_soak_cli(
                fake_engine,
                _soak_args(tmp_path / "w-sh2", tmp_path / "r-sh2.json", gpu_lock=gpu_lock),
                env=_clean_env(**{GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}),
                pass_fds=(sh_fd, slot_fd),
            ),
        ]

    # Then: matched inherited LOCK_EX stays held even after parent closes; shared slot refuses
    assert locked_after_parent_close is True and inh_rc == 0, inh_stderr
    assert json.loads(report_path.read_bytes())["status"] == "passed"
    assert _can_acquire_shared_lock(gpu_lock) is True
    assert all(
        proc.returncode != 0 and EXCLUSIVE_GPU_ERROR_CODE in proc.stderr for proc in shared_runs
    )


def test_should_refuse_spoofed_or_unbacked_cli_when_no_exclusive_lock_is_held(
    tmp_path: Path,
) -> None:
    # Given: a private gpu.lock held shared and direct CLI invocations with spoofed/unset env
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    fake_engine = _write_gated_fake_engine(tmp_path)
    started = tmp_path / "never.started"
    base_args = _soak_args(tmp_path / "work", tmp_path / "report.json")

    # When: invoking spoofed exclusive (with/without authority), unbacked CLI, and --list-routes
    with _running_lock_holder(gpu_lock, tmp_path, "shared"):
        refused = [
            _run_soak_cli(
                fake_engine, base_args, env=_clean_env(SOAK_GATE_STARTED=str(started), **extra)
            )
            for extra in (
                {GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE},
                {GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE, GPU_AUTHORITY_ENV: str(gpu_lock)},
                {},
            )
        ]
        listed = subprocess.run(
            [
                sys.executable,
                "-m",
                "kamerton_benchmark.soak",
                "--repository-root",
                str(REPO_ROOT),
                "--list-routes",
            ],
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=_POLL_TIMEOUT_SECONDS,
            check=False,
        )

    # Then: every spoofed or unbacked run refuses before driver start; --list-routes stays offline
    assert all(proc.returncode != 0 and EXCLUSIVE_GPU_ERROR_CODE in proc.stderr for proc in refused)
    assert not started.exists() and listed.returncode == 0
    assert len(require_array(json.loads(listed.stdout)["routes"], "routes")) == (
        _EXPECTED_SHIPPING_ROUTES
    )


def test_should_refuse_guarded_readers_and_timeout_lease_when_authority_lock_is_held_shared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: Process 1 holding LOCK_SH on private gpu.lock with KAMERTON_GPU_AUTHORITY configured
    sys_root, proc_root = _build_fake_sys_and_proc(tmp_path)
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    plan = _gpu_acquisition_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(
        acquisition, "observe_kfd_clients", lambda _root: observe_kfd_clients(sys_root)
    )
    route = soak_route_spec(REPO_ROOT, "dotnet_educational", "cpu_scalar")
    settings = SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1)
    paths = SoakPaths(proc_root=proc_root, sys_root=sys_root)
    monkeypatch.delenv(GPU_RUN_MODE_ENV, raising=False)
    monkeypatch.delenv(GPU_SLOT_ENV, raising=False)
    monkeypatch.setenv(GPU_AUTHORITY_ENV, str(gpu_lock))

    # When: every guarded reader runs and exclusive_gpu_lease times out against Process 1's LOCK_SH
    with _running_lock_holder(gpu_lock, tmp_path, "shared"):
        with pytest.raises(BenchmarkError) as kfd_err:
            observe_kfd_clients(sys_root)
        with pytest.raises(BenchmarkError) as diag_err:
            diagnostic_environment(sys_root)
        with pytest.raises(BenchmarkError) as mem_err:
            MemorySampler(proc_root=proc_root, sys_root=sys_root)
        with pytest.raises(BenchmarkError) as util_err:
            UtilizationSampler(sys_root=sys_root, enabled=True)
        with pytest.raises(BenchmarkError) as hw_err:
            resource_guard(plan, launching=True)
        with pytest.raises(BenchmarkError) as sensor_err:
            sample_soak_sensors({4242}, proc_root=proc_root, sys_root=sys_root)
        with pytest.raises(BenchmarkError) as soak_err:
            run_soak_session(route, _StubSoakDriver(), settings, paths=paths)
        with (
            pytest.raises(BenchmarkError, match="timed out waiting") as wait_err,
            exclusive_gpu_lease("timeout-probe", timeout_seconds=_LEASE_TIMEOUT_SECONDS),
        ):
            pass
        leftover_markers = list((tmp_path / "gpu-priority").glob("exclusive-*.json"))

    # Then: every reader fails closed with BENCH_EXCLUSIVE_GPU_REQUIRED and timeout cleans markers
    for caught in (kfd_err, diag_err, mem_err, util_err, hw_err, sensor_err, soak_err, wait_err):
        assert caught.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert leftover_markers == []
