"""External Linux counters: bounded samples, not allocation traces or attribution.

Host memory readings (/proc/<pid>/status VmRSS/VmHWM and wait4 ru_maxrss) are owned-process
scoped. Graphics memory readings (/sys/class/drm/card*/device/mem_info_{vram,gtt}_used) are
device-wide across all clients (not process-attributed) and therefore require exclusive GPU
access; for process-scoped GPU memory, use steady_step_memory's /proc/<pid>/fdinfo reader.
"""

from __future__ import annotations

import resource
import time
from pathlib import Path

from ..jsonio import JsonObject, JsonValue
from ..supervision.process_supervision import MAXIMUM_DEVICE_COUNT, counter_text, graphics_cards
from .exclusive_gpu import require_exclusive_gpu_access

# The utilization observer already uses a one-second diagnostic cadence. These
# are observer resource bounds, not new measurement/fitness acceptance limits.
INTERVAL_NS = 1_000_000_000
MAXIMUM_COUNTER = (1 << 53) - 1  # RFC 8785 exact JSON integer serialization domain.
MAXIMUM_PROCESSES = 4096  # Bounded supervisor census, not a claim of completeness.
MAXIMUM_DEVICES = MAXIMUM_DEVICE_COUNT
_KERNEL_KB_FIELD_PARTS = 3  # /proc/<pid>/status fields are label, integer, kB.
_PROC_STAT_FLAGS_INDEX = 6  # Field9, after stripping pid/comm; state(field3) is index0.
_LINUX_PF_EXITING = 0x00000004
MEMORY_SCHEMA = "kamerton.external-memory-observation/v1"
MAIN_SCOPE = "observed_owned_process_rss_sum_shared_pages_may_repeat"
HIGH_WATER_SCOPE = "largest_post_exec_kernel_process_high_water_not_concurrent_tree_peak"
GPU_SCOPE = "device_wide_vram_and_gtt_including_all_clients_not_process_attributed"


class CounterSamples:
    """Retain coverage failures even if a later counter read succeeds."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        self.maximum: int | None = None
        self.count = self.attempts = self.failures = 0
        self.reason: str | None = "no_readable_sample"

    def observe(self, value: int | None, reason: str | None = None) -> None:
        self.attempts += 1
        if value is None:
            self.failures += 1
            self.reason = reason or "counter_unavailable"
            return
        self.maximum = max(value, self.maximum or 0)
        self.count += 1
        if not self.failures:
            self.reason = None

    def document(self) -> JsonObject:
        return {
            "status": "observed" if self.maximum is not None else "unknown",
            "value_bytes": self.maximum,
            "sample_count": self.count,
            "attempt_count": self.attempts,
            "failure_count": self.failures,
            "scope": self.scope,
            "reason": self.reason,
        }


def _kilobytes(rows: list[str], field: str) -> int:
    values = [row.split() for row in rows if row.startswith(field + ":")]
    if len(values) != 1 or len(values[0]) != _KERNEL_KB_FIELD_PARTS or values[0][2] != "kB":
        raise ValueError("memory field is absent or malformed")
    value = int(values[0][1])
    if not 0 <= value <= MAXIMUM_COUNTER // 1024:
        raise ValueError("memory field exceeds counter domain")
    return value * 1024


def _device_counter(path: Path) -> int:
    value = int(counter_text(path))
    if not 0 <= value <= MAXIMUM_COUNTER:
        raise ValueError("device memory exceeds counter domain")
    return value


def _exiting_address_space(directory: Path, rows: list[str]) -> bool:
    if _exited(rows):
        return True
    if any(row.startswith("VmRSS:") for row in rows):
        return False
    fields = counter_text(directory / "stat").rsplit(")", 1)[1].split()
    flags = int(fields[_PROC_STAT_FLAGS_INDEX])
    if flags < 0:
        raise ValueError("process flags must be unsigned")
    return bool(flags & _LINUX_PF_EXITING)


class MemorySampler:
    """Owned-process host sampler plus device-wide DRM sampler (requires exclusive GPU access)."""

    def __init__(
        self,
        proc_root: Path = Path("/proc"),
        sys_root: Path = Path("/sys"),
        *,
        observe_graphics: bool = True,
    ) -> None:
        self._proc, self._sys = proc_root, sys_root
        self._observe_graphics_enabled = observe_graphics
        self._next_ns = 0
        self._main = CounterSamples(MAIN_SCOPE)
        self._high_water = CounterSamples(HIGH_WATER_SCOPE)
        self._devices: dict[str, tuple[dict[str, int | None], dict[str, CounterSamples]]] = {}
        self._gpu_attempts = self._gpu_failures = self._cpu_ns = 0
        self._gpu_reason: str | None = (
            "no_visible_graphics_memory_counter"
            if observe_graphics
            else "graphics_observation_requires_exclusive_gpu_access"
        )
        self._final_attempted = False
        if observe_graphics:
            self._baseline()

    def _baseline(self) -> None:
        """Capture device-wide prelaunch VRAM/GTT baseline; requires exclusive GPU access."""
        require_exclusive_gpu_access("device-wide DRM memory baseline observation")
        started = time.process_time_ns()
        self._gpu_attempts += 1
        failed = False
        try:
            for card in graphics_cards(self._sys):
                identity = str((card / "device").resolve(strict=True))
                if identity in self._devices:
                    continue
                baselines: dict[str, int | None] = {}
                counters: dict[str, CounterSamples] = {}
                for pool in ("vram", "gtt"):
                    counters[pool] = CounterSamples(GPU_SCOPE)
                    try:
                        baselines[pool] = _device_counter(card / "device" / f"mem_info_{pool}_used")
                    except OSError, ValueError:
                        baselines[pool] = None
                        failed = True
                self._devices[identity] = (baselines, counters)
            if failed:
                self._gpu_reason = "graphics_prelaunch_baseline_unavailable"
        except FileNotFoundError:
            self._gpu_reason = "graphics_inventory_unavailable"
            failed = True
        except OSError, ValueError:
            self._gpu_reason = "graphics_inventory_unreadable_or_over_bound"
            failed = True
        finally:
            self._gpu_failures += int(failed)
            self._cpu_ns += time.process_time_ns() - started

    def poll(self, owned: set[int], *, force: bool = False) -> None:
        now = time.monotonic_ns()
        if not force and now < self._next_ns:
            return
        self._next_ns = now + INTERVAL_NS
        self._final_attempted |= force
        started = time.process_time_ns()
        try:
            self._observe_main(owned)
            if self._observe_graphics_enabled:
                self._observe_graphics()
        finally:
            self._cpu_ns += time.process_time_ns() - started

    def _observe_main(self, owned: set[int]) -> None:
        total, count, high_water = 0, 0, None
        reason: str | None = None
        if len(owned) > MAXIMUM_PROCESSES:
            reason = "owned_process_inventory_exceeds_observer_bound"
        else:
            for pid in sorted(owned):
                try:
                    path = self._proc / str(pid) / "status"
                    rows = counter_text(path).splitlines()
                    if _exiting_address_space(path.parent, rows):
                        continue
                    total += _kilobytes(rows, "VmRSS")
                    if total > MAXIMUM_COUNTER:
                        raise ValueError("summed memory exceeds counter domain")
                    count += 1
                    try:
                        value = _kilobytes(rows, "VmHWM")
                        high_water = max(value, high_water or 0)
                    except ValueError:
                        pass  # RSS remains valid; the independent HWM reading stays unknown.
                except FileNotFoundError:
                    continue  # Exited between supervisor census and read.
                except OSError, ValueError, IndexError:
                    reason = "owned_process_memory_sample_incomplete"
        if count or reason is not None:
            self._main.observe(total if count and reason is None else None, reason)
            self._high_water.observe(high_water, "kernel_process_high_water_unavailable")

    def reaped(
        self, _pid: int, usage: resource.struct_rusage, *, preexec_floor_kb: int | None = None
    ) -> None:
        """Admit only an absolute root high-water above its confirmed pre-exec floor.

        No subtraction: <= floor cannot distinguish engine usage from inherited/guard RSS.
        Kernel waited-child semantics remain; this is not a concurrent summed tree peak.
        """
        value = usage.ru_maxrss
        valid = isinstance(value, int) and 0 <= value <= MAXIMUM_COUNTER // 1024
        floor_valid = (
            isinstance(preexec_floor_kb, int) and 0 <= preexec_floor_kb <= MAXIMUM_COUNTER // 1024
        )
        reason = "wait4_maxrss_unavailable"
        if valid:
            reason = (
                "guard_exec_floor_unavailable"
                if not floor_valid
                else "wait4_high_water_not_above_preexec_floor"
            )
        above = valid and floor_valid and preexec_floor_kb is not None and value > preexec_floor_kb
        self._high_water.observe(value * 1024 if above else None, reason)

    def _observe_graphics(self) -> None:
        """Poll device-wide DRM VRAM/GTT counters; requires exclusive GPU access."""
        require_exclusive_gpu_access("device-wide DRM memory observation")
        self._gpu_attempts += 1
        failed = False
        try:
            cards = graphics_cards(self._sys)
            present = {str((card / "device").resolve(strict=True)): card for card in cards}
            if present.keys() != self._devices.keys():
                raise ValueError("graphics inventory changed after prelaunch baseline")
            for identity, (baselines, counters) in self._devices.items():
                for pool, counter in counters.items():
                    try:
                        value = _device_counter(
                            present[identity] / "device" / f"mem_info_{pool}_used"
                        )
                        if baselines[pool] is None:
                            raise ValueError("prelaunch baseline unavailable")
                        counter.observe(value)
                    except OSError, ValueError:
                        counter.observe(None, "graphics_counter_or_prelaunch_baseline_unavailable")
                        failed = True
            if failed:
                self._gpu_failures += 1
                self._gpu_reason = "graphics_counter_or_prelaunch_baseline_unavailable"
            if self._devices and not self._gpu_failures:
                self._gpu_reason = None
        except FileNotFoundError:
            self._gpu_reason = "graphics_inventory_unavailable"
            self._gpu_failures += 1
        except OSError, ValueError:
            self._gpu_reason = "graphics_inventory_changed_unreadable_or_over_bound"
            self._gpu_failures += 1

    def finish(self) -> JsonObject:
        devices: list[JsonValue] = []
        for identity, (baselines, counters) in sorted(self._devices.items()):
            device: JsonObject = {"device_identity": identity}
            for pool, counter in counters.items():
                baseline = baselines[pool]
                device[pool] = {
                    **counter.document(),
                    "baseline_bytes": baseline,
                    "maximum_delta_bytes": counter.maximum - baseline
                    if counter.maximum is not None and baseline is not None
                    else None,
                }
            devices.append(device)
        complete = bool(devices) and all(
            counter.count for _, counters in self._devices.values() for counter in counters.values()
        )
        return {
            "schema": MEMORY_SCHEMA,
            "basis": "largest_sampled_value_not_allocation_peak",
            "interval_ns": INTERVAL_NS,
            "final_poll_attempted": self._final_attempted,
            "observer_counter_read_cpu_ns": self._cpu_ns,
            "main_memory": self._main.document(),
            "process_high_water": self._high_water.document(),
            "graphics_memory": {
                "status": "observed" if complete else "unknown",
                "scope": GPU_SCOPE,
                "attempt_count": self._gpu_attempts,
                "failure_count": self._gpu_failures,
                "reason": (self._gpu_reason or "graphics_counter_or_prelaunch_baseline_unavailable")
                if not complete or self._gpu_failures
                else None,
                "devices": devices,
            },
            "perturbation": "in_window_observer_unqualified_no_subtraction",
        }


def _exited(rows: list[str]) -> bool:
    return any(
        row.startswith("State:") and row.split()[1:2] in (["Z"], ["X"], ["x"]) for row in rows
    )
