"""Soak telemetry: process-scoped memory peaks and exclusive machine-wide GPU/thermal sensors.

Memory sampling (``read_process_drm_devices`` via ``/proc/<pid>/fdinfo`` and
``SoakMemorySampler`` via ``VmHWM`` + ``fdinfo``) is process-scoped. Minute-level
utilization, thermal, and power sensors in ``sample_soak_sensors`` read machine-wide sysfs
counters (``gpu_busy_percent``, GPU/CPU ``hwmon`` temperature and power) and therefore
require exclusive GPU access.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from ..jsonio import JsonObject
from ..machine.exclusive_gpu import EXCLUSIVE_GPU_SCOPE, require_exclusive_gpu_access
from ..machine.steady_step_memory import (
    DEFAULT_GPU_POLL_INTERVAL_NS,
    read_process_drm_devices,
    read_process_high_water,
    reset_process_high_water,
)
from ..supervision.process_supervision import counter_text, graphics_cards

UNAVAILABLE = "unavailable"
HOST_MEMORY_METHOD = "proc_status_vmhwm"
GPU_MEMORY_METHOD = "proc_fdinfo_drm_memory_vram_plus_gtt"
MACHINE_WIDE_SENSOR_SCOPE = EXCLUSIVE_GPU_SCOPE
_CPU_HWMON = frozenset(("k10temp", "coretemp", "zenpower", "acpitz"))
_NS_PER_S = 1_000_000_000


def _status_fields(path: Path) -> dict[str, str]:
    with suppress(OSError, ValueError):
        return {
            part[0].strip(): part[2].strip()
            for line in counter_text(path).splitlines()
            if (part := line.partition(":"))[1]
        }
    return {}


def _scaled_vals(paths: list[Path], scale: float) -> list[float]:
    vals: list[float] = []
    for path in paths:
        with suppress(OSError, ValueError):
            vals.append(round(int(counter_text(path)) / scale, 3))
    return vals


def _drm_devices(sys_root: Path) -> list[Path]:
    with suppress(OSError, ValueError):
        return [card / "device" for card in graphics_cards(sys_root)]
    return []


def sample_soak_sensors(
    pids: set[int], proc_root: Path = Path("/proc"), sys_root: Path = Path("/sys")
) -> JsonObject:
    """Capture one minute-level snapshot (process-scoped memory + machine-wide GPU/thermal)."""
    require_exclusive_gpu_access("soak machine-wide GPU/thermal sensor sampling")
    rows = [_status_fields(proc_root / str(pid) / "status") for pid in sorted(pids)]
    rss = [int(row["VmRSS"].split()[0]) * 1024 for row in rows if "VmRSS" in row]
    thr = [int(row["Threads"]) for row in rows if "Threads" in row]
    fds: list[int] = []
    for pid in sorted(pids):
        with suppress(OSError):
            fds.append(sum(1 for _ in (proc_root / str(pid) / "fd").iterdir()))
    cpu_nodes: list[Path] = []
    for node in sorted(sys_root.glob("class/hwmon/hwmon*")):
        with suppress(OSError, ValueError):
            if counter_text(node / "name") in _CPU_HWMON:
                cpu_nodes.append(node / "temp1_input")
    freqs = _scaled_vals(
        sorted(sys_root.glob("devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")), 1000.0
    )
    devices = _drm_devices(sys_root)
    mem_cur: JsonObject = {
        "host": sum(rss) if rss else UNAVAILABLE,
        **read_process_drm_devices(pids, proc_root=proc_root),
    }
    out: JsonObject = {
        "memory_current_bytes": mem_cur,
        "open_files": sum(fds) if fds else UNAVAILABLE,
        "thread_count": sum(thr) if thr else UNAVAILABLE,
        "cpu_freq_mhz": round(sum(freqs) / len(freqs), 3) if freqs else UNAVAILABLE,
    }
    for key, paths, scale in (
        ("gpu_busy_percent", [dev / "gpu_busy_percent" for dev in devices], 1.0),
        (
            "gpu_temp_c",
            [node for dev in devices for node in sorted(dev.glob("hwmon/hwmon*/temp1_input"))],
            1000.0,
        ),
        (
            "gpu_power_w",
            [
                *[
                    node
                    for dev in devices
                    for node in sorted(dev.glob("hwmon/hwmon*/power1_average"))
                ],
                *[
                    node
                    for dev in devices
                    for node in sorted(dev.glob("hwmon/hwmon*/power1_input"))
                ],
            ],
            1e6,
        ),
        ("cpu_temp_c", cpu_nodes, 1000.0),
    ):
        vals = _scaled_vals(paths, scale)
        out[key] = vals[0] if vals else UNAVAILABLE
    return out


class SoakMemorySampler:
    """Tracks host VmHWM and <=100 ms sampled per-device GPU peaks per soak phase."""

    def __init__(
        self,
        pids_fn: Callable[[], set[int]],
        proc_root: Path = Path("/proc"),
        poll_interval_ns: int = DEFAULT_GPU_POLL_INTERVAL_NS,
    ) -> None:
        self._pids_fn = pids_fn
        self._proc_root = proc_root
        self._interval_s = poll_interval_ns / _NS_PER_S
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._phase = "warmup"
        self._thread: threading.Thread | None = None
        self.peaks: dict[str, dict[str, int]] = {"warmup": {}, "measured": {}}
        self.vmhwm_reset_supported = False
        self.gpu_poll_count = 0

    def start(self) -> None:
        self.poll_once()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._interval_s):
            self.poll_once()

    def _poll_locked(self) -> None:
        pids = self._pids_fn()
        hwm, _ = read_process_high_water(pids, proc_root=self._proc_root)
        gpus = read_process_drm_devices(pids, proc_root=self._proc_root)
        target = self.peaks[self._phase]
        if hwm is not None:
            target["host"] = max(target.get("host", 0), hwm)
        for dev, amt in gpus.items():
            target[dev] = max(target.get(dev, 0), amt)
        self.gpu_poll_count += 1

    def poll_once(self) -> None:
        with self._lock:
            self._poll_locked()

    def snapshot(self, phase: str) -> JsonObject:
        with self._lock:
            return dict(sorted(self.peaks[phase].items()))

    def switch_to_measured(self) -> None:
        with self._lock:
            self._poll_locked()
            applied, _ = reset_process_high_water(self._pids_fn(), proc_root=self._proc_root)
            self.vmhwm_reset_supported = applied
            self._phase = "measured"
            self._poll_locked()

    def stop(self) -> tuple[dict[str, int], dict[str, int]]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._lock:
            self._poll_locked()
            return dict(self.peaks["warmup"]), dict(self.peaks["measured"])
