"""CPU-only controls verifying machine-wide GPU readers require a verified exclusive lease."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from contextlib import suppress
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from benchmark_support import LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS
from benchmark_worker_support import _write_executable
from hardware_limits.test_hardware_limits_context import create_native_acquisition_plan
from kamerton_benchmark.hardware_limits import acquisition
from kamerton_benchmark.hardware_limits.acquisition import (
    Acquisition,
    acquire_native_probe,
    resource_guard,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object, sha256_bytes
from kamerton_benchmark.machine.exclusive_gpu import (
    EXCLUSIVE_GPU_ERROR_CODE,
    EXCLUSIVE_GPU_MODE,
    GPU_AUTHORITY_ENV,
    GPU_RUN_MODE_ENV,
    GPU_SLOT_ENV,
    SHARED_GPU_MODE,
    exclusive_gpu_child_environment,
    exclusive_gpu_lease,
    has_exclusive_gpu_lease,
    held_exclusive_gpu_descriptors,
    require_exclusive_gpu_access,
)
from kamerton_benchmark.machine.measurement_fitness import (
    diagnostic_environment,
    observe_fitness,
    observe_kfd_clients,
)
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.machine.steady_step_memory import read_process_drm_devices
from kamerton_benchmark.soak import (
    SoakPaths,
    SoakSettings,
    run_soak_session,
    sample_soak_sensors,
    soak_route_spec,
)
from kamerton_benchmark.soak import __main__ as soak_cli
from kamerton_benchmark.storage.queue_authority import machine_lock
from kamerton_benchmark.supervision.process_supervision import (
    UtilizationSampler,
    process_descendants,
)
from kamerton_benchmark.supervision.worker import WorkerClient

_REPO_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_GPU_BUSY_PERCENT = 2.0
_GPU_PCI_BUS_ID = "0000:c4:00.0"
_GPU_PROBE_ARGS = (
    "--compute-rows",
    "8",
    "--compute-contraction",
    "8",
    "--compute-columns",
    "8",
    "--bandwidth-bytes",
    "4096",
    "--operand-format",
    "bf16",
)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def _build_fake_sys_and_proc(root: Path) -> tuple[Path, Path]:
    sys_root, proc_root = root / "sys", root / "proc"
    _write_text(sys_root / "class/drm/card0/device/gpu_busy_percent", "2\n")
    _write_text(sys_root / "class/drm/card0/device/mem_info_vram_used", "4096\n")
    _write_text(sys_root / "class/drm/card0/device/mem_info_gtt_used", "8192\n")
    _write_text(sys_root / "class/drm/card0/device/hwmon/hwmon0/temp1_input", "51000\n")
    _write_text(sys_root / "class/drm/card0/device/hwmon/hwmon0/power1_average", "15000000\n")
    _write_text(sys_root / "class/drm/card0/device/pp_dpm_sclk", "0: 600Mhz *\n")
    _write_text(sys_root / "class/hwmon/hwmon1/name", "k10temp\n")
    _write_text(sys_root / "class/hwmon/hwmon1/temp1_label", "Tctl\n")
    _write_text(sys_root / "class/hwmon/hwmon1/temp1_input", "48000\n")
    _write_text(sys_root / "class/power_supply/AC0/type", "Mains\n")
    _write_text(sys_root / "class/power_supply/AC0/online", "1\n")
    _write_text(sys_root / "class/platform-profile/platform-profile-0/profile", "performance\n")
    (sys_root / "class/kfd/kfd/proc").mkdir(parents=True, exist_ok=True)
    _write_text(proc_root / "loadavg", "0.10 0.10 0.10 1/64 100\n")
    _write_text(proc_root / "meminfo", "MemAvailable:    16777216 kB\n")
    _write_text(
        proc_root / "4242/status",
        "State:\tS (sleeping)\nVmHWM:\t1024 kB\nVmRSS:\t512 kB\nThreads:\t2\n",
    )
    _write_text(
        proc_root / "4242/fdinfo/3",
        "drm-client-id:\t7\ndrm-pdev:\t0000:c4:00.0\ndrm-memory-vram:\t2 MiB\n",
    )
    (proc_root / "4242/fd").mkdir(parents=True, exist_ok=True)
    return sys_root, proc_root


def _clear_gpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (GPU_AUTHORITY_ENV, GPU_RUN_MODE_ENV, GPU_SLOT_ENV):
        monkeypatch.delenv(name, raising=False)


def _private_lock(root: Path, name: str = "gpu.lock") -> Path:
    path = root / name
    path.touch()
    return path


def _gpu_acquisition_plan(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Acquisition:
    cpu_plan = create_native_acquisition_plan(tmp_path, monkeypatch, "")
    return replace(
        cpu_plan,
        target="gpu",
        gpu_pci_bus_id=_GPU_PCI_BUS_ID,
        native_arguments=_GPU_PROBE_ARGS,
    )


class _StubSoakDriver:
    def __init__(self, *, inject_shared_on_step: bool = False) -> None:
        self._inject_shared = inject_shared_on_step
        self.steps = 0

    def pids(self) -> set[int]:
        return {4242}

    def run_step(self) -> int:
        self.steps += 1
        if self._inject_shared:
            os.environ[GPU_RUN_MODE_ENV] = SHARED_GPU_MODE
        return 10_000_000

    def finish(self) -> None:
        return None

    def replay_warmup_loss(self, _warmup_steps: int) -> float | None:
        return 1.5

    def measure_end_loss(self) -> float | None:
        return 1.0


@pytest.mark.parametrize(
    "env",
    [
        pytest.param({}, id="unset-no-lease"),
        pytest.param({GPU_RUN_MODE_ENV: "", GPU_SLOT_ENV: ""}, id="empty-cleared-no-lease"),
        pytest.param({GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}, id="spoofed-exclusive"),
        pytest.param({GPU_RUN_MODE_ENV: SHARED_GPU_MODE}, id="shared-mode"),
        pytest.param({GPU_RUN_MODE_ENV: SHARED_GPU_MODE, GPU_SLOT_ENV: "1"}, id="shared-with-slot"),
        pytest.param({GPU_SLOT_ENV: "0"}, id="slot-without-mode"),
        pytest.param(
            {GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE, GPU_SLOT_ENV: "0"},
            id="contradictory-exclusive-with-slot",
        ),
        pytest.param({GPU_RUN_MODE_ENV: "concurrent"}, id="unknown-mode"),
        pytest.param({GPU_RUN_MODE_ENV: " "}, id="whitespace-mode"),
    ],
)
def test_should_enforce_exclusive_gpu_access_when_mode_or_slot_env_is_set(
    tmp_path: Path, env: dict[str, str]
) -> None:
    # Given: an unleased GPU environment mapping and a private lock for backed verification
    gpu_lock = _private_lock(tmp_path)

    # When: checking exclusive GPU access without a lease and under a backed exclusive kernel lease
    with pytest.raises(BenchmarkError) as unleased_err:
        require_exclusive_gpu_access("probe", environ=env)
    with exclusive_gpu_lease("probe", lock_path=gpu_lock, environ={}) as lease:
        require_exclusive_gpu_access(
            "probe", environ={GPU_RUN_MODE_ENV: EXCLUSIVE_GPU_MODE}, lock_path=gpu_lock
        )

    # Then: every unleased mapping fails closed while a backed exclusive kernel lease succeeds
    assert lease.inherited is False and lease.descriptor >= 0
    assert unleased_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert "requires exclusive GPU access" in str(unleased_err.value)


def test_should_refuse_all_hardware_readers_when_environment_is_completely_unset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: private synthetic sysfs/procfs roots with all GPU authority/mode/slot env vars unset
    sys_root, proc_root = _build_fake_sys_and_proc(tmp_path)
    gpu_lock, machine_lock_path = _private_lock(tmp_path), tmp_path / "machine.lock"
    gpu_exec: JsonObject = {"target_id": "gpu", "engine_id": "cpp_hip"}
    gpu_binding: JsonObject = {"gpu_device_path": str(sys_root / "class/drm/card0/device")}
    cpu_exec: JsonObject = {"target_id": "cpu", "engine_id": "dotnet_educational"}
    gpu_plan = _gpu_acquisition_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(
        acquisition, "observe_kfd_clients", lambda _root: observe_kfd_clients(sys_root)
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=200 * (1 << 30)))
    route = soak_route_spec(_REPO_ROOT, "dotnet_educational", "cpu_scalar")
    settings = SoakSettings(warmup_seconds=1, measured_seconds=1, minute_interval_seconds=1)
    paths = SoakPaths(proc_root=proc_root, sys_root=sys_root)
    _clear_gpu_env(monkeypatch)

    # When: every machine-wide GPU reader runs unset, then offline/CPU paths, then under a lease
    refused: list[BenchmarkError] = []
    with machine_lock(machine_lock_path) as lock:
        for call in (
            lambda: observe_kfd_clients(sys_root),
            lambda: observe_fitness(
                gpu_exec, gpu_binding, lock, sys_root=sys_root, proc_root=proc_root
            ),
            lambda: diagnostic_environment(sys_root),
            lambda: MemorySampler(proc_root=proc_root, sys_root=sys_root),
            lambda: UtilizationSampler(sys_root=sys_root, enabled=True),
            lambda: resource_guard(gpu_plan, launching=True),
            lambda: acquire_native_probe(gpu_plan),
            lambda: sample_soak_sensors({4242}, proc_root=proc_root, sys_root=sys_root),
            lambda: run_soak_session(route, _StubSoakDriver(), settings, paths=paths),
        ):
            with pytest.raises(BenchmarkError) as caught:
                call()
            refused.append(caught.value)
        cpu_obs = observe_fitness(cpu_exec, {}, lock, sys_root=sys_root, proc_root=proc_root)
    host_only_mem = MemorySampler(proc_root=proc_root, sys_root=sys_root, observe_graphics=False)
    host_only_diag = diagnostic_environment(sys_root, include_gpu=False)
    host_only_util = UtilizationSampler(sys_root=sys_root, enabled=True, observe_gpu=False)
    fdinfo_bytes = read_process_drm_devices({4242}, proc_root=proc_root)
    list_rc = soak_cli.main(["--repository-root", str(_REPO_ROOT), "--list-routes"])
    with exclusive_gpu_lease("private-root-control", lock_path=gpu_lock):
        kfd_ok = observe_kfd_clients(sys_root)
        diag_ok = diagnostic_environment(sys_root)
        mem_ok = MemorySampler(proc_root=proc_root, sys_root=sys_root)
        mem_ok.poll({4242}, force=True)
        mem_doc = mem_ok.finish()
        util_doc = UtilizationSampler(sys_root=sys_root, enabled=True).finish()
        resource_guard(gpu_plan, launching=True)
        soak_obs = sample_soak_sensors({4242}, proc_root=proc_root, sys_root=sys_root)

    # Then: every GPU reader fails closed when unset; offline/CPU paths and leased readers succeed
    assert all(err.code == EXCLUSIVE_GPU_ERROR_CODE for err in refused)
    assert require_object(cpu_obs["gpu"], "gpu")["applicable"] is False
    assert require_object(host_only_mem.finish()["graphics_memory"], "gm")["attempt_count"] == 0
    assert host_only_diag["mains"] is not None and host_only_util.finish()["gpu_counters"] == []
    assert fdinfo_bytes == {"gpu:0000:c4:00.0": 2 * 1024 * 1024} and list_rc == 0
    assert kfd_ok["status"] == "observed" and diag_ok["mains"] is not None
    assert require_object(mem_doc["graphics_memory"], "gm")["status"] == "observed"
    assert util_doc["observer_mode"] == "enabled"
    assert soak_obs["gpu_busy_percent"] == _EXPECTED_GPU_BUSY_PERCENT


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        pytest.param(GPU_RUN_MODE_ENV, SHARED_GPU_MODE, id="shared-mode"),
        pytest.param(GPU_SLOT_ENV, "1", id="gpu-slot"),
    ],
)
def test_should_refuse_measurement_fitness_readers_when_shared_gpu_slot_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    # Given: a fake sysfs/procfs tree, private GPU lock, and an active shared GPU slot environment
    sys_root, proc_root = _build_fake_sys_and_proc(tmp_path)
    gpu_exec: JsonObject = {"target_id": "gpu", "engine_id": "cpp_hip"}
    gpu_binding: JsonObject = {"gpu_device_path": str(sys_root / "class/drm/card0/device")}
    cpu_exec: JsonObject = {"target_id": "cpu", "engine_id": "dotnet_educational"}
    lock_path, gpu_lock = tmp_path / "machine.lock", _private_lock(tmp_path)
    _clear_gpu_env(monkeypatch)
    monkeypatch.setenv(env_key, env_val)

    # When: KFD, diagnostic, and GPU fitness readers run under shared, spoofed, and leased modes
    with pytest.raises(BenchmarkError) as kfd_err:
        observe_kfd_clients(sys_root)
    with pytest.raises(BenchmarkError) as diag_err:
        diagnostic_environment(sys_root)
    with machine_lock(lock_path) as lock:
        with pytest.raises(BenchmarkError) as gpu_err:
            observe_fitness(gpu_exec, gpu_binding, lock, sys_root=sys_root, proc_root=proc_root)
        cpu_obs = observe_fitness(cpu_exec, {}, lock, sys_root=sys_root, proc_root=proc_root)
        _clear_gpu_env(monkeypatch)
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        with pytest.raises(BenchmarkError) as spoof_err:
            observe_fitness(gpu_exec, gpu_binding, lock, sys_root=sys_root, proc_root=proc_root)
    _clear_gpu_env(monkeypatch)
    with exclusive_gpu_lease("fitness", lock_path=gpu_lock):
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        kfd_ok = observe_kfd_clients(sys_root)
        diag_ok = diagnostic_environment(sys_root)
        with machine_lock(lock_path) as lock:
            gpu_obs = observe_fitness(
                gpu_exec, gpu_binding, lock, sys_root=sys_root, proc_root=proc_root
            )

    # Then: shared and spoofed exclusive refuse fail-closed while CPU-only and backed lease succeed
    assert kfd_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert diag_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert gpu_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert spoof_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert require_object(cpu_obs["gpu"], "gpu")["applicable"] is False
    assert kfd_ok["status"] == "observed" and diag_ok["mains"] is not None
    assert require_object(gpu_obs["gpu"], "gpu")["applicable"] is True


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        pytest.param(GPU_RUN_MODE_ENV, SHARED_GPU_MODE, id="shared-mode"),
        pytest.param(GPU_SLOT_ENV, "0", id="gpu-slot"),
    ],
)
def test_should_refuse_device_wide_memory_sampler_when_shared_gpu_slot_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    # Given: a fake sysfs/procfs tree with DRM memory counters, per-process fdinfo, and a GPU lock
    sys_root, proc_root = _build_fake_sys_and_proc(tmp_path)
    gpu_lock = _private_lock(tmp_path)
    _clear_gpu_env(monkeypatch)

    # When: MemorySampler runs under shared, spoofed exclusive, backed exclusive, and mid-run swap
    monkeypatch.setenv(env_key, env_val)
    with pytest.raises(BenchmarkError) as init_err:
        MemorySampler(proc_root=proc_root, sys_root=sys_root)
    fdinfo_bytes = read_process_drm_devices({4242}, proc_root=proc_root)
    _clear_gpu_env(monkeypatch)
    monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
    with pytest.raises(BenchmarkError) as spoof_err:
        MemorySampler(proc_root=proc_root, sys_root=sys_root)
    _clear_gpu_env(monkeypatch)
    with exclusive_gpu_lease("memory-sampler", lock_path=gpu_lock):
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        sampler = MemorySampler(proc_root=proc_root, sys_root=sys_root)
        sampler.poll({4242}, force=True)
        observed = sampler.finish()
        monkeypatch.setenv(env_key, env_val)
        with pytest.raises(BenchmarkError) as poll_err:
            sampler.poll({4242}, force=True)

    # Then: shared, spoofed, and mid-run swap refuse while backed exclusive and fdinfo succeed
    assert init_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert spoof_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert poll_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert fdinfo_bytes == {"gpu:0000:c4:00.0": 2 * 1024 * 1024}
    assert require_object(observed["graphics_memory"], "graphics")["status"] == "observed"


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        pytest.param(GPU_RUN_MODE_ENV, SHARED_GPU_MODE, id="shared-mode"),
        pytest.param(GPU_SLOT_ENV, "2", id="gpu-slot"),
    ],
)
def test_should_refuse_hardware_limits_acquisition_when_shared_gpu_slot_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    # Given: a valid GPU hardware-limits acquisition plan, private GPU lock, and shared slot env
    sys_root, _ = _build_fake_sys_and_proc(tmp_path)
    gpu_lock = _private_lock(tmp_path)
    plan = _gpu_acquisition_plan(tmp_path, monkeypatch)
    monkeypatch.setattr(
        acquisition, "observe_kfd_clients", lambda _root: observe_kfd_clients(sys_root)
    )
    monkeypatch.setattr(shutil, "disk_usage", lambda _path: SimpleNamespace(free=200 * (1 << 30)))
    _clear_gpu_env(monkeypatch)
    monkeypatch.setenv(env_key, env_val)

    # When: GPU resource_guard and acquire_native_probe run under shared, spoofed, and backed leases
    with pytest.raises(BenchmarkError) as guard_err:
        resource_guard(plan, launching=True)
    with pytest.raises(BenchmarkError) as acq_err:
        acquire_native_probe(plan)
    _clear_gpu_env(monkeypatch)
    monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
    with pytest.raises(BenchmarkError) as spoof_err:
        resource_guard(plan, launching=True)
    _clear_gpu_env(monkeypatch)
    with exclusive_gpu_lease("hardware-limits", lock_path=gpu_lock):
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        resource_guard(plan, launching=True)

    # Then: shared and spoofed exclusive refuse fail-closed while backed exclusive lease passes
    assert guard_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert acq_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert spoof_err.value.code == EXCLUSIVE_GPU_ERROR_CODE


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        pytest.param(GPU_RUN_MODE_ENV, SHARED_GPU_MODE, id="shared-mode"),
        pytest.param(GPU_SLOT_ENV, "1", id="gpu-slot"),
    ],
)
def test_should_refuse_soak_sensors_runner_and_cli_when_shared_gpu_slot_is_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    # Given: a fake sysfs/procfs tree, private GPU lock, soak route, and stub driver
    sys_root, proc_root = _build_fake_sys_and_proc(tmp_path)
    gpu_lock = _private_lock(tmp_path)
    paths = SoakPaths(proc_root=proc_root, sys_root=sys_root)
    route = soak_route_spec(_REPO_ROOT, "dotnet_educational", "cpu_scalar")
    settings = SoakSettings(warmup_seconds=1, measured_seconds=45, minute_interval_seconds=1)
    now_ns = [1_000_000_000]

    def ticking_clock() -> int:
        now_ns[0] += 500_000_000
        return now_ns[0]

    _clear_gpu_env(monkeypatch)
    monkeypatch.setenv(env_key, env_val)

    # When: soak sensors, runner, and CLI run under shared, unbacked, mid-run swap, and leased modes
    with pytest.raises(BenchmarkError) as sensor_err:
        sample_soak_sensors({4242}, proc_root=proc_root, sys_root=sys_root)
    stub = _StubSoakDriver()
    with pytest.raises(BenchmarkError) as runner_err:
        run_soak_session(route, stub, settings, clock_ns=ticking_clock, paths=paths)
    with pytest.raises(BenchmarkError) as cli_err:
        soak_cli.main(
            [
                "--repository-root",
                str(_REPO_ROOT),
                "--gpu-lock",
                str(gpu_lock),
                "--engine",
                "dotnet_educational",
                "--backend",
                "cpu_scalar",
            ]
        )
    list_rc = soak_cli.main(["--repository-root", str(_REPO_ROOT), "--list-routes"])
    _clear_gpu_env(monkeypatch)
    with pytest.raises(BenchmarkError) as unbacked_cli_err:
        soak_cli.main(
            [
                "--repository-root",
                str(_REPO_ROOT),
                "--engine",
                "dotnet_educational",
                "--backend",
                "cpu_scalar",
            ]
        )
    with exclusive_gpu_lease("soak", lock_path=gpu_lock):
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        with pytest.raises(BenchmarkError) as mid_err:
            run_soak_session(
                route,
                _StubSoakDriver(inject_shared_on_step=True),
                settings,
                clock_ns=ticking_clock,
                paths=paths,
            )
        monkeypatch.setenv(GPU_RUN_MODE_ENV, EXCLUSIVE_GPU_MODE)
        obs = sample_soak_sensors({4242}, proc_root=proc_root, sys_root=sys_root)
        report = run_soak_session(
            route, _StubSoakDriver(), settings, clock_ns=ticking_clock, paths=paths
        )

    # Then: shared, unbacked CLI, and mid-run swap refuse while --list-routes and lease succeed
    assert sensor_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert runner_err.value.code == EXCLUSIVE_GPU_ERROR_CODE and stub.steps == 0
    assert cli_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert unbacked_cli_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert mid_err.value.code == EXCLUSIVE_GPU_ERROR_CODE
    assert list_rc == 0
    assert obs["gpu_busy_percent"] == _EXPECTED_GPU_BUSY_PERCENT
    assert report["status"] == "passed"


_CHILD_LEASE_PROBE = (
    "import sys; from pathlib import Path; "
    "from kamerton_benchmark.jsonio import BenchmarkError; "
    "from kamerton_benchmark.machine.exclusive_gpu import has_exclusive_gpu_lease; "
    "from kamerton_benchmark.machine.measurement_fitness import observe_kfd_clients; "
    "leased = has_exclusive_gpu_lease(); "
    "\ntry:\n"
    "    outcome = observe_kfd_clients(Path(sys.argv[1]))['status']\n"
    "except BenchmarkError as err:\n"
    "    outcome = err.code\n"
    "print(f'{leased}:{outcome}')"
)


def _probe_child_lease(sys_root: Path, env: dict[str, str], pass_fds: tuple[int, ...]) -> str:
    completed = subprocess.run(
        [sys.executable, "-c", _CHILD_LEASE_PROBE, str(sys_root)],
        env=env,
        pass_fds=pass_fds,
        capture_output=True,
        text=True,
        timeout=LOAD_SAFE_SUBPROCESS_TIMEOUT_SECONDS,
        check=True,
    )
    return completed.stdout.strip()


def _worker_grandchild_holds_lock(monitor_pid: int, lock_path: Path) -> tuple[bool, bool]:
    worker_pids = sorted(process_descendants(monitor_pid))
    assert len(worker_pids) == 1
    worker_pid = worker_pids[0]
    env_entries = Path(f"/proc/{worker_pid}/environ").read_bytes().split(b"\x00")
    has_env = f"{GPU_AUTHORITY_ENV}={lock_path}".encode() in env_entries
    target_stat = lock_path.stat()
    has_write_lock_fd = False
    for entry in Path(f"/proc/{worker_pid}/fd").iterdir():
        with suppress(OSError):
            info = entry.stat()
            if (info.st_dev, info.st_ino) == (target_stat.st_dev, target_stat.st_ino):
                fdinfo = Path(f"/proc/{worker_pid}/fdinfo/{entry.name}").read_text(encoding="ascii")
                if any("FLOCK" in line and "WRITE" in line for line in fdinfo.splitlines()):
                    has_write_lock_fd = True
                    break
    return has_env, has_write_lock_fd


def test_should_propagate_explicit_lock_authority_across_exec_when_worker_launches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: private lock/sysfs, fake worker executable, and all GPU authority/mode/slot vars unset
    sys_root, _ = _build_fake_sys_and_proc(tmp_path)
    gpu_lock = _private_lock(tmp_path)
    executable = _write_executable(tmp_path / "fake-engine", "import sys; sys.exit(0)\n")
    digest = sha256_bytes(executable.read_bytes())
    bundle = tmp_path / "bundle"
    (bundle / "work").mkdir(parents=True)
    _clear_gpu_env(monkeypatch)
    clean_env = dict(os.environ)
    clean_env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (str(_REPO_ROOT / "tools/test-harness/src"), clean_env.get("PYTHONPATH")))
    )
    exec_fd = os.open(executable, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)

    # When: probing child exec and real WorkerClient both unleased and under explicit --gpu-lock
    try:
        unleased_env = exclusive_gpu_child_environment()
        unleased_fds = held_exclusive_gpu_descriptors()
        unleased_probe = _probe_child_lease(sys_root, clean_env, ())
        unleased_client = WorkerClient(exec_fd, digest, bundle)
        try:
            unleased_client.ping()
            unleased_worker = _worker_grandchild_holds_lock(unleased_client._process.pid, gpu_lock)
        finally:
            unleased_client.close()
        with exclusive_gpu_lease("explicit-lock-exec", lock_path=gpu_lock):
            parent_leased = has_exclusive_gpu_lease()
            leased_env = exclusive_gpu_child_environment()
            leased_fds = held_exclusive_gpu_descriptors()
            leased_probe = _probe_child_lease(sys_root, {**clean_env, **leased_env}, leased_fds)
            env_only_probe = _probe_child_lease(sys_root, {**clean_env, **leased_env}, ())
            leased_client = WorkerClient(exec_fd, digest, bundle)
            try:
                leased_client.ping()
                leased_worker = _worker_grandchild_holds_lock(leased_client._process.pid, gpu_lock)
                leased_client.disable_utilization_for_qualification()
                leased_reply = leased_client.execute("work", 10)
            finally:
                leased_client.close()
    finally:
        os.close(exec_fd)

    # Then: explicit lease carries authority+FD across exec; env-only and unleased workers stay off
    assert unleased_env == {} and unleased_fds == ()
    assert unleased_probe == f"False:{EXCLUSIVE_GPU_ERROR_CODE}"
    assert unleased_worker == (False, False)
    assert parent_leased is True and leased_env == {GPU_AUTHORITY_ENV: str(gpu_lock)}
    assert len(leased_fds) == 1 and leased_probe == "True:observed"
    assert env_only_probe == f"False:{EXCLUSIVE_GPU_ERROR_CODE}"
    assert leased_worker == (True, True) and leased_reply["status"] == "succeeded"
