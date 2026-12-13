"""Unit tests for the standalone soak runner, sensors, and pass/fail gates."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.steady_step_memory import (
    read_process_drm_devices,
    reset_process_high_water,
)
from kamerton_benchmark.soak import (
    GPU_MEMORY_METHOD,
    HOST_MEMORY_METHOD,
    SOAK_REPORT_SCHEMA,
    UNAVAILABLE,
    SoakMemorySampler,
    SoakPaths,
    SoakSettings,
    render_soak_curves_svg,
    run_soak_session,
    sample_soak_sensors,
    soak_route_spec,
    soak_route_table,
)
from kamerton_benchmark.soak import sensors as soak_sensors

_REPO_ROOT = Path(__file__).resolve().parents[4]
_MIB = 1024**2
_EXPECTED_SHIPPING_ROUTES = 19
_EXPECTED_MEASURED_STEPS = 45
_EXPECTED_LIVE_MINUTES = 47
_EXPECTED_OPEN_FILES = 3
_EXPECTED_THREADS = 4
_MIN_THREADED_POLLS = 4
_CADENCE_MS = 100.0
_SPIKE_STEP = 3
_DROP_STEP = 4
_WARMUP_STEPS = 2


@pytest.fixture(autouse=True)
def _private_gpu_lease(tmp_path: Path) -> Iterator[None]:
    gpu_lock = tmp_path / "soak-runner-gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("soak-runner-unit-test", lock_path=gpu_lock):
        yield


def _write_fake_proc_and_sys(
    root: Path,
    pid: int,
    host_kib: tuple[int, int],
    *,
    gpu_devices: dict[str, tuple[int, int]] | None = None,
    include_sys_sensors: bool = True,
) -> tuple[Path, Path]:
    vmhwm_kib, vmrss_kib = host_kib
    proc_root = root / "proc"
    pid_dir = proc_root / str(pid)
    (pid_dir / "fd").mkdir(parents=True, exist_ok=True)
    (pid_dir / "fdinfo").mkdir(parents=True, exist_ok=True)
    (pid_dir / "status").write_text(
        f"Name:\tengine\nVmHWM:\t{vmhwm_kib} kB\nVmRSS:\t{vmrss_kib} kB\nThreads:\t4\n",
        encoding="ascii",
    )
    (pid_dir / "clear_refs").write_text("", encoding="ascii")
    for fd_idx in range(_EXPECTED_OPEN_FILES):
        (pid_dir / "fd" / str(fd_idx)).write_text("", encoding="ascii")
    for old_fdinfo in (pid_dir / "fdinfo").iterdir():
        old_fdinfo.unlink()
    if gpu_devices:
        for idx, (pdev, (vram_mib, gtt_mib)) in enumerate(sorted(gpu_devices.items())):
            content = (
                f"drm-pdev:\t{pdev}\ndrm-client-id:\t{idx + 10}\n"
                f"drm-memory-vram:\t{vram_mib} MiB\ndrm-memory-gtt:\t{gtt_mib} MiB\n"
            )
            (pid_dir / "fdinfo" / str(idx)).write_text(content, encoding="ascii")
            (pid_dir / "fdinfo" / str(idx + 100)).write_text(content, encoding="ascii")
    sys_root = root / "sys"
    if include_sys_sensors:
        card_hwmon = sys_root / "class/drm/card0/device/hwmon/hwmon0"
        card_hwmon.mkdir(parents=True, exist_ok=True)
        (sys_root / "class/drm/card0/device/gpu_busy_percent").write_text("87\n", encoding="ascii")
        (card_hwmon / "temp1_input").write_text("62500\n", encoding="ascii")
        (card_hwmon / "power1_average").write_text("48500000\n", encoding="ascii")
        cpufreq = sys_root / "devices/system/cpu/cpu0/cpufreq"
        cpufreq.mkdir(parents=True, exist_ok=True)
        (cpufreq / "scaling_cur_freq").write_text("3800000\n", encoding="ascii")
        cpu_hwmon = sys_root / "class/hwmon/hwmon1"
        cpu_hwmon.mkdir(parents=True, exist_ok=True)
        (cpu_hwmon / "name").write_text("k10temp\n", encoding="ascii")
        (cpu_hwmon / "temp1_input").write_text("54000\n", encoding="ascii")
    else:
        sys_root.mkdir(parents=True, exist_ok=True)
    return proc_root, sys_root


def _str_list(report: JsonObject, key: str) -> list[str]:
    return [str(item) for item in require_array(report[key], key)]


def test_should_cover_all_nineteen_shipping_routes_when_checking_soak_route_table() -> None:
    # Given: the canonical shipping route table in benchmarks/route-names.json
    route_names = json.loads((_REPO_ROOT / "benchmarks/route-names.json").read_bytes())
    expected = {
        (row["engine_id"], row["backend_id"], row["device"]) for row in route_names["routes"]
    }

    # When: building the soak route table and looking up each shipping route
    table = soak_route_table(_REPO_ROOT)
    actual = {(spec.engine_id, spec.backend_id, spec.device): spec for spec in table}

    # Then: all 19 shipping routes appear with valid device, existing profile, batch, and reason
    assert len(table) == _EXPECTED_SHIPPING_ROUTES and set(actual) == expected
    for engine_id, backend_id, device in expected:
        spec = soak_route_spec(_REPO_ROOT, engine_id, backend_id, device)
        assert spec == actual[engine_id, backend_id, device] and spec.reason
        assert spec.network_profile in {"network_1", "network_2"} and spec.batch_size in {1, 64}
        net_slug = spec.network_profile.replace("_", "-")
        assert (
            _REPO_ROOT / f"benchmarks/profiles/{net_slug}-batch{spec.batch_size}.json"
        ).is_file()
    with pytest.raises(ValueError, match="unknown soak route"):
        soak_route_spec(_REPO_ROOT, "missing_engine", "missing_backend")


@pytest.mark.parametrize(
    "lose_gpu_readings",
    (
        pytest.param(False, id="continuous-gpu-readings"),
        pytest.param(True, id="lost-gpu-readings"),
    ),
)
def test_should_judge_and_render_svg_when_running_synthetic_live_gpu_soak(
    tmp_path: Path, lose_gpu_readings: bool
) -> None:
    # Given: a synthetic live GPU session with 100 ms polling and a transient GPU spike
    pid = 4242
    proc_root, sys_root = _write_fake_proc_and_sys(
        tmp_path, pid, (512 * 1024, 400 * 1024), gpu_devices={"0000:c5:00.0": (1000, 200)}
    )
    now_ns = [1_000_000_000]
    step_num = [0]

    class FakeDriver:
        def pids(self) -> set[int]:
            return {pid}

        def run_step(self) -> int:
            step_num[0] += 1
            if step_num[0] == _SPIKE_STEP:
                _write_fake_proc_and_sys(
                    tmp_path,
                    pid,
                    (520 * 1024, 410 * 1024),
                    gpu_devices={"0000:c5:00.0": (1050, 200)},
                )
            elif step_num[0] == _DROP_STEP:
                _write_fake_proc_and_sys(
                    tmp_path,
                    pid,
                    (520 * 1024, 410 * 1024),
                    gpu_devices=None if lose_gpu_readings else {"0000:c5:00.0": (1000, 200)},
                )
            now_ns[0] += 1_000_000_000
            return 50_000_000

        def replay_warmup_loss(self, warmup_steps: int) -> float:
            assert warmup_steps == _WARMUP_STEPS
            return 2.0

        def measure_end_loss(self) -> float:
            return 1.5

        def finish(self) -> None:
            return None

    short_settings = SoakSettings(
        warmup_seconds=_WARMUP_STEPS,
        measured_seconds=_EXPECTED_MEASURED_STEPS,
        minute_interval_seconds=1,
    )

    # When: running the standalone soak session with shortened non-default settings
    report = run_soak_session(
        soak_route_spec(_REPO_ROOT, "cpp_hip", "rocm_hip"),
        FakeDriver(),
        short_settings,
        clock_ns=lambda: now_ns[0],
        paths=SoakPaths(proc_root=proc_root, sys_root=sys_root),
    )
    svg = render_soak_curves_svg(report)

    # Then: the peak survives missing late fdinfo, but that variant cannot pass the trend gate
    assert report["schema"] == SOAK_REPORT_SCHEMA and report["flags"] == []
    assert report["status"] == ("failed" if lose_gpu_readings else "passed")
    assert report["hard_failures"] == (
        ["memory_trend_unavailable:gpu:0000:c5:00.0:incomplete_current_series"]
        if lose_gpu_readings
        else []
    )
    assert report["release_evidence"] is False
    assert set(require_object(report["changed_settings"], "changed")) == {
        "warmup_seconds",
        "measured_seconds",
        "minute_interval_seconds",
    }
    mem = require_object(report["memory_comparison"], "mem")
    assert require_object(mem["host"], "host")["method"] == HOST_MEMORY_METHOD
    gpu_mem = require_object(mem["gpu:0000:c5:00.0"], "gpu")
    assert gpu_mem["basis"] == "sampled_maximum" and gpu_mem["method"] == GPU_MEMORY_METHOD
    assert gpu_mem["cadence_ms"] == _CADENCE_MS
    assert gpu_mem["warmup_peak_bytes"] == 1200 * _MIB
    assert gpu_mem["measured_peak_bytes"] == 1250 * _MIB
    assert len(require_array(report["minute_samples"], "samples")) == _EXPECTED_LIVE_MINUTES
    assert report["step_counts"] == {"warmup": _WARMUP_STEPS, "measured": _EXPECTED_MEASURED_STEPS}
    assert "<svg " in svg and "<polyline " in svg and "gpu:0000:c5:00.0" in svg
    with pytest.raises(ValueError, match="invalid soak settings"):
        SoakSettings(gpu_poll_interval_ns=200_000_000)


def test_should_report_crash_failure_when_live_soak_step_raises(tmp_path: Path) -> None:
    # Given: a live soak driver whose engine crashes mid-session
    pid = 6060
    proc_root, sys_root = _write_fake_proc_and_sys(tmp_path, pid, (300 * 1024, 200 * 1024))
    now_ns = [1_000_000_000]

    class CrashingDriver:
        def pids(self) -> set[int]:
            return {pid}

        def run_step(self) -> int:
            now_ns[0] += 1_000_000_000
            raise RuntimeError("engine exited unexpectedly")

        def replay_warmup_loss(self, _warmup_steps: int) -> float:
            return 1.0

        def measure_end_loss(self) -> float:
            return 1.0

        def finish(self) -> None:
            return None

    # When: running the soak session against the crashing driver
    report = run_soak_session(
        soak_route_spec(_REPO_ROOT, "dotnet_optimized", "cpu_simd"),
        CrashingDriver(),
        SoakSettings(warmup_seconds=1, measured_seconds=2, minute_interval_seconds=1),
        clock_ns=lambda: now_ns[0],
        paths=SoakPaths(proc_root=proc_root, sys_root=sys_root),
    )

    # Then: soak fails closed with an explicit crash hard failure
    assert report["status"] == "failed"
    assert any(
        "crash:RuntimeError: engine exited unexpectedly" in item
        for item in _str_list(report, "hard_failures")
    )


def test_should_record_unavailable_sensors_and_poll_threaded_sampler_when_running_soak(
    tmp_path: Path,
) -> None:
    # Given: a process without sysfs sensors and a threaded 20 ms multi-GPU sampler
    pid = 5151
    proc_root, sys_root = _write_fake_proc_and_sys(
        tmp_path,
        pid,
        (200 * 1024, 150 * 1024),
        gpu_devices={"0000:01:00.0": (500, 100), "0000:02:00.0": (800, 50)},
        include_sys_sensors=False,
    )

    # When: sampling OS sensors and running the background sampler across warmup -> measured
    obs = sample_soak_sensors({pid}, proc_root=proc_root, sys_root=sys_root)
    sampler = SoakMemorySampler(lambda: {pid}, proc_root=proc_root, poll_interval_ns=20_000_000)
    sampler.start()
    time.sleep(0.07)
    sampler.switch_to_measured()
    time.sleep(0.05)
    warm_peaks, meas_peaks = sampler.stop()
    empty_svg = render_soak_curves_svg({"minute_samples": [obs]})

    # Then: absent OS sensors record 'unavailable'; multi-GPU devices stay separate and polled
    assert obs["gpu_busy_percent"] == UNAVAILABLE and obs["gpu_temp_c"] == UNAVAILABLE
    assert obs["gpu_power_w"] == UNAVAILABLE
    assert obs["cpu_freq_mhz"] == UNAVAILABLE and obs["cpu_temp_c"] == UNAVAILABLE
    assert obs["open_files"] == _EXPECTED_OPEN_FILES and obs["thread_count"] == _EXPECTED_THREADS
    assert warm_peaks["gpu:0000:01:00.0"] == 600 * _MIB
    assert warm_peaks["gpu:0000:02:00.0"] == 850 * _MIB
    assert meas_peaks["gpu:0000:01:00.0"] == 600 * _MIB
    assert sampler.gpu_poll_count >= _MIN_THREADED_POLLS
    assert UNAVAILABLE in empty_svg


def _write_card1_fdinfo(fdinfo_file: Path, amount_bytes: int) -> None:
    fdinfo_file.write_text(
        f"drm-pdev:\tcard1\ndrm-client-id:\t7\n"
        f"drm-memory-vram:\t{amount_bytes} B\ndrm-memory-gtt:\t0 B\n",
        encoding="ascii",
    )


def test_should_keep_warmup_peak_out_of_measured_when_handoff_races_fdinfo_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: real procfs fixtures starting at card1=500 MB & VmHWM=600_000 kB during warmup
    pid, warmup_gpu, measured_gpu = 6262, 500_000_000, 100_000_000
    warmup_host_kib, measured_host_kib = 600_000, 200_000
    proc_root, _ = _write_fake_proc_and_sys(
        tmp_path, pid, (warmup_host_kib, 150_000), include_sys_sensors=False
    )
    fdinfo_file = proc_root / str(pid) / "fdinfo/0"
    status_file = proc_root / str(pid) / "status"
    _write_card1_fdinfo(fdinfo_file, warmup_gpu)
    captured_warmup = threading.Event()
    release_warmup = threading.Event()
    switch_done = threading.Event()
    read_calls = 0

    def _gated_drm(pids: set[int], *, proc_root: Path = Path("/proc")) -> dict[str, int]:
        nonlocal read_calls
        result = read_process_drm_devices(pids, proc_root=proc_root)
        read_calls += 1
        if read_calls == 1:
            captured_warmup.set()
            assert release_warmup.wait(timeout=5.0)
        return result

    def _reset_with_hwm_drop(
        pids: set[int], *, proc_root: Path = Path("/proc")
    ) -> tuple[bool, str | None]:
        applied, reason = reset_process_high_water(pids, proc_root=proc_root)
        status_file.write_text(
            f"Name:\tengine\nVmHWM:\t{measured_host_kib} kB\nVmRSS:\t150000 kB\nThreads:\t4\n",
            encoding="ascii",
        )
        return applied, reason

    def _run_switch() -> None:
        sampler.switch_to_measured()
        switch_done.set()

    monkeypatch.setattr(soak_sensors, "read_process_drm_devices", _gated_drm)
    monkeypatch.setattr(soak_sensors, "reset_process_high_water", _reset_with_hwm_drop)
    sampler = SoakMemorySampler(lambda: {pid}, proc_root=proc_root)

    # When: a warmup poll captures card1=500 MB, switch_to_measured races it with 100 MB on disk
    poller = threading.Thread(target=sampler.poll_once)
    poller.start()
    assert captured_warmup.wait(timeout=5.0)
    _write_card1_fdinfo(fdinfo_file, measured_gpu)
    switcher = threading.Thread(target=_run_switch)
    switcher.start()
    blocked_while_warmup_in_flight = not switch_done.wait(timeout=0.05)
    release_warmup.set()
    poller.join(timeout=5.0)
    switcher.join(timeout=5.0)
    warm_peaks, meas_peaks = sampler.stop()

    # Then: phase transition waits for the in-flight warmup read; 500 MB stays strictly in warmup
    assert blocked_while_warmup_in_flight is True
    assert not poller.is_alive() and not switcher.is_alive()
    assert sampler.vmhwm_reset_supported is True
    assert warm_peaks["gpu:card1"] == warmup_gpu and meas_peaks["gpu:card1"] == measured_gpu
    assert (
        warm_peaks["host"] == warmup_host_kib * 1024
        and meas_peaks["host"] == measured_host_kib * 1024
    )
