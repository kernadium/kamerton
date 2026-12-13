"""External steady-step OS VmHWM (clear_refs=5) and per-process DRM fdinfo GPU memory."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, JsonValue, require_integer, require_object
from ..supervision.process_supervision import counter_text
from ..time_budget.duration_schedule import MAXIMUM_STARTS_PER_POINT
from .measurement_memory_observer import MAXIMUM_COUNTER, MAXIMUM_PROCESSES

DEFAULT_GPU_POLL_INTERVAL_NS = 100_000_000
MAXIMUM_GPU_POLL_INTERVAL_NS = 100_000_000
MAXIMUM_FDINFO_ENTRIES = 8192
MAXIMUM_SCORED_SESSIONS = MAXIMUM_STARTS_PER_POINT
STEADY_MAIN_SCOPE = "steady_step_post_warmup_vmhwm_after_clear_refs_reset"
PROCESS_GPU_SCOPE = "per_process_drm_fdinfo_sampled_held_memory_including_runtime_pool"
EXTERNAL_MEMORY_ORIGIN = "external_harness_os_and_driver"
_UNIT_MULTIPLIERS = {
    "B": 1,
    "KiB": 1024,
    "MiB": 1024**2,
    "GiB": 1024**3,
    "TiB": 1024**4,
    "kB": 1024,
}
_KERNEL_KB_FIELD_PARTS = 3
_DRM_SIZE_FIELD_PARTS = 2


def _parse_vmhwm_bytes(rows: list[str]) -> int:
    matches = [row.split() for row in rows if row.startswith("VmHWM:")]
    if len(matches) != 1 or len(matches[0]) != _KERNEL_KB_FIELD_PARTS or matches[0][2] != "kB":
        raise ValueError("VmHWM field is absent or malformed")
    value = int(matches[0][1])
    if not 0 <= value <= MAXIMUM_COUNTER // 1024:
        raise ValueError("VmHWM value exceeds counter domain")
    return value * 1024


def _parse_drm_size_bytes(raw_value: str) -> int:
    parts = raw_value.strip().split()
    if len(parts) == 1:
        amount, unit = int(parts[0]), "B"
    elif len(parts) == _DRM_SIZE_FIELD_PARTS:
        amount, unit = int(parts[0]), parts[1]
    else:
        raise ValueError("drm memory field is malformed")
    multiplier = _UNIT_MULTIPLIERS.get(unit)
    if multiplier is None or amount < 0:
        raise ValueError("drm memory unit or magnitude is invalid")
    total = amount * multiplier
    if total > MAXIMUM_COUNTER:
        raise ValueError("drm memory value exceeds counter domain")
    return total


def reset_process_high_water(
    pids: set[int], *, proc_root: Path = Path("/proc")
) -> tuple[bool, str | None]:
    """Write 5 to /proc/<pid>/clear_refs at warm-up end to reset kernel VmHWM."""
    if not pids:
        return False, "no_owned_process_for_clear_refs"
    if len(pids) > MAXIMUM_PROCESSES:
        return False, "owned_process_inventory_exceeds_observer_bound"
    applied = 0
    for pid in sorted(pids):
        clear_refs = proc_root / str(pid) / "clear_refs"
        try:
            descriptor = os.open(clear_refs, os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                if os.write(descriptor, b"5\n") != len(b"5\n"):
                    return False, "proc_clear_refs_write_failed"
            finally:
                os.close(descriptor)
            applied += 1
        except FileNotFoundError, ProcessLookupError:
            continue
        except OSError:
            return False, "proc_clear_refs_write_failed"
    if applied == 0:
        return False, "no_live_process_for_clear_refs"
    return True, None


def read_process_high_water(
    pids: set[int], *, proc_root: Path = Path("/proc")
) -> tuple[int | None, str | None]:
    """Sum kernel VmHWM across owned live PIDs for one session; return total or explicit reason."""
    if not pids:
        return None, "no_owned_process_for_vmhwm"
    if len(pids) > MAXIMUM_PROCESSES:
        return None, "owned_process_inventory_exceeds_observer_bound"
    total = 0
    observed = 0
    for pid in sorted(pids):
        status_path = proc_root / str(pid) / "status"
        try:
            value = _parse_vmhwm_bytes(counter_text(status_path).splitlines())
            total += value
            observed += 1
        except FileNotFoundError, ProcessLookupError:
            continue
        except OSError, ValueError:
            return None, "proc_status_vmhwm_unreadable"
    if observed == 0 or total <= 0:
        return None, "proc_status_vmhwm_unavailable"
    if total > MAXIMUM_COUNTER:
        return None, "proc_status_vmhwm_exceeds_counter_domain"
    return total, None


@dataclass(frozen=True, slots=True)
class ProcessDrmSample:
    """One deduplicated per-process DRM memory observation across owned PIDs."""

    total_bytes: int | None
    vram_bytes: int | None
    gtt_bytes: int | None
    client_count: int
    reason: str | None


def _parse_fdinfo_client(text: str) -> tuple[str, str, int, int] | None:
    client_id: str | None = None
    pdev: str | None = None
    vram = 0
    gtt = 0
    has_drm_memory = False
    for line in text.splitlines():
        key, sep, raw = line.partition(":")
        if not sep:
            continue
        label = key.strip()
        if label == "drm-client-id":
            client_id = raw.strip()
        elif label == "drm-pdev":
            pdev = raw.strip()
        elif label == "drm-memory-vram":
            vram = _parse_drm_size_bytes(raw)
            has_drm_memory = True
        elif label == "drm-memory-gtt":
            gtt = _parse_drm_size_bytes(raw)
            has_drm_memory = True
    if not has_drm_memory:
        return None
    if not client_id:
        raise ValueError("drm-memory entry lacks drm-client-id")
    device = f"gpu:{pdev}" if pdev else "gpu0"
    return client_id, device, vram, gtt


def _scan_pid_fdinfo(
    fdinfo_dir: Path, clients: dict[tuple[str, str], tuple[int, int]], scanned_fds: int
) -> tuple[int, str | None]:
    try:
        entries = sorted(fdinfo_dir.iterdir())
    except FileNotFoundError, ProcessLookupError:
        return scanned_fds, None
    except OSError:
        return scanned_fds, "proc_fdinfo_unreadable"
    for entry in entries:
        scanned_fds += 1
        if scanned_fds > MAXIMUM_FDINFO_ENTRIES:
            return scanned_fds, "proc_fdinfo_exceeds_observer_bound"
        try:
            parsed = _parse_fdinfo_client(counter_text(entry))
        except FileNotFoundError, ProcessLookupError:
            continue
        except OSError, ValueError:
            return scanned_fds, "proc_fdinfo_drm_counter_malformed"
        if parsed is None:
            continue
        client_id, device, vram, gtt = parsed
        key = (device, client_id)
        previous = clients.get(key)
        clients[key] = (
            (vram, gtt) if previous is None else (max(previous[0], vram), max(previous[1], gtt))
        )
    return scanned_fds, None


def _collect_drm_clients(
    pids: set[int], *, proc_root: Path
) -> tuple[dict[tuple[str, str], tuple[int, int]], str | None]:
    if not pids or len(pids) > MAXIMUM_PROCESSES:
        reason = (
            "no_owned_process_for_drm_fdinfo"
            if not pids
            else "owned_process_inventory_exceeds_observer_bound"
        )
        return {}, reason
    clients: dict[tuple[str, str], tuple[int, int]] = {}
    scanned_fds = 0
    for pid in sorted(pids):
        scanned_fds, error = _scan_pid_fdinfo(proc_root / str(pid) / "fdinfo", clients, scanned_fds)
        if error is not None:
            return {}, error
    return clients, None


def read_process_drm_memory(pids: set[int], *, proc_root: Path = Path("/proc")) -> ProcessDrmSample:
    """Read /proc/<pid>/fdinfo drm-memory-* deduplicated by drm-client-id across owned PIDs."""
    clients, error = _collect_drm_clients(pids, proc_root=proc_root)
    if error is not None:
        return ProcessDrmSample(None, None, None, 0, error)
    if not clients:
        return ProcessDrmSample(None, None, None, 0, "no_drm_fdinfo_memory_counters_observed")
    # Preserve single-client-id deduplication across devices if the same client appears twice.
    by_client: dict[str, tuple[int, int]] = {}
    for (_device, client_id), (vram, gtt) in clients.items():
        prev = by_client.get(client_id)
        by_client[client_id] = (
            (vram, gtt) if prev is None else (max(prev[0], vram), max(prev[1], gtt))
        )
    vram_total = sum(pair[0] for pair in by_client.values())
    gtt_total = sum(pair[1] for pair in by_client.values())
    held_total = vram_total + gtt_total
    if held_total == 0 or held_total > MAXIMUM_COUNTER:
        reason = (
            "drm_fdinfo_reported_zero_bytes"
            if held_total == 0
            else "drm_memory_exceeds_counter_domain"
        )
        return ProcessDrmSample(None, None, None, len(by_client), reason)
    return ProcessDrmSample(held_total, vram_total, gtt_total, len(by_client), None)


def read_process_drm_devices(pids: set[int], *, proc_root: Path = Path("/proc")) -> dict[str, int]:
    """Read per-device /proc/<pid>/fdinfo VRAM+GTT bytes deduplicated by (device, client)."""
    clients, error = _collect_drm_clients(pids, proc_root=proc_root)
    if error is not None or not clients:
        return {}
    totals: dict[str, int] = {}
    for (device, _client_id), (vram, gtt) in clients.items():
        if vram + gtt > 0:
            totals[device] = totals.get(device, 0) + vram + gtt
    return totals


class SteadyStepMemoryObserver:
    """Post-warmup VmHWM (clear_refs=5) and <=100ms sampled per-process DRM fdinfo observer."""

    def __init__(
        self,
        *,
        observe_gpu: bool = False,
        proc_root: Path = Path("/proc"),
        polling_interval_ns: int = DEFAULT_GPU_POLL_INTERVAL_NS,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        require_integer(
            polling_interval_ns, 1, MAXIMUM_GPU_POLL_INTERVAL_NS, "GPU memory polling interval"
        )
        self._observe_gpu = observe_gpu
        self._proc_root = proc_root
        self._interval_ns = polling_interval_ns
        self._clock_ns = clock_ns
        self._active = False
        self._next_poll_ns = 0
        self._clear_refs_applied = False
        self._main_bytes: int | None = None
        self._main_attempts = 0
        self._main_failures = 0
        self._main_reason: str | None = "measured_run_not_observed"
        self._gpu_peak_bytes: int | None = None
        self._gpu_peak_vram: int | None = None
        self._gpu_peak_gtt: int | None = None
        self._gpu_samples = 0
        self._gpu_attempts = 0
        self._gpu_failures = 0
        self._gpu_reason: str | None = "measured_run_not_observed"
        self._final_poll_attempted = False

    def begin_measured_run(self, pids: set[int]) -> None:
        """Reset VmHWM via clear_refs=5 at warm-up end and arm <=100ms GPU sampling for RUN(N)."""
        applied, reason = reset_process_high_water(pids, proc_root=self._proc_root)
        self._clear_refs_applied = applied
        if not applied:
            self._main_failures += 1
            self._main_reason = reason or "proc_clear_refs_write_failed"
        self._active = True
        self._next_poll_ns = 0

    def poll_measured_run(self, pids: set[int], *, force: bool = False) -> None:
        """Sample per-process DRM fdinfo at <=100ms cadence during the measured RUN(N)."""
        if not self._active or not self._observe_gpu:
            return
        now = self._clock_ns()
        if not force and now < self._next_poll_ns:
            return
        self._next_poll_ns = now + self._interval_ns
        self._gpu_attempts += 1
        sample = read_process_drm_memory(pids, proc_root=self._proc_root)
        if sample.total_bytes is None:
            self._gpu_failures += 1
            self._gpu_reason = sample.reason or "drm_fdinfo_unavailable"
            return
        self._gpu_samples += 1
        if self._gpu_peak_bytes is None or sample.total_bytes >= self._gpu_peak_bytes:
            self._gpu_peak_bytes = sample.total_bytes
            self._gpu_peak_vram = sample.vram_bytes
            self._gpu_peak_gtt = sample.gtt_bytes
        if self._gpu_failures == 0:
            self._gpu_reason = None

    def end_measured_run(self, pids: set[int]) -> None:
        """Execute mandatory final GPU fdinfo poll and read steady-step post-RUN VmHWM."""
        if not self._active:
            return
        if self._observe_gpu:
            self._final_poll_attempted = True
            self.poll_measured_run(pids, force=True)
        self._active = False
        self._main_attempts += 1
        if not self._clear_refs_applied:
            return
        peak, reason = read_process_high_water(pids, proc_root=self._proc_root)
        if peak is None:
            self._main_failures += 1
            self._main_reason = reason or "proc_status_vmhwm_unavailable"
        else:
            self._main_bytes = peak
            self._main_reason = None

    def document(self) -> JsonObject:
        """Emit separate, never-summed steady-step main memory and per-process GPU memory."""
        include_gpu = self._observe_gpu
        main_observed = self._clear_refs_applied and self._main_bytes is not None
        main_record: JsonObject = {
            "status": "observed" if main_observed else "unknown",
            "value_bytes": self._main_bytes if main_observed else None,
            "per_session_bytes": [self._main_bytes if main_observed else None],
            "clear_refs_reset_applied": self._clear_refs_applied,
            "sample_count": 1 if main_observed else 0,
            "attempt_count": max(self._main_attempts, 1 if self._main_failures else 0),
            "failure_count": self._main_failures,
            "scope": STEADY_MAIN_SCOPE,
            "reason": None if main_observed else (self._main_reason or "vmhwm_unavailable"),
        }
        gpu_record: JsonValue = None
        if include_gpu:
            gpu_observed = (
                self._final_poll_attempted
                and self._gpu_peak_bytes is not None
                and self._gpu_peak_vram is not None
                and self._gpu_peak_gtt is not None
                and self._gpu_samples > 0
            )
            gpu_record = {
                "status": "observed" if gpu_observed else "unknown",
                "value_bytes": self._gpu_peak_bytes if gpu_observed else None,
                "vram_bytes": self._gpu_peak_vram if gpu_observed else None,
                "gtt_bytes": self._gpu_peak_gtt if gpu_observed else None,
                "per_session_bytes": [self._gpu_peak_bytes if gpu_observed else None],
                "polling_interval_ns": self._interval_ns,
                "final_poll_attempted": self._final_poll_attempted,
                "client_ids_deduplicated": True,
                "sample_count": self._gpu_samples,
                "attempt_count": self._gpu_attempts,
                "failure_count": self._gpu_failures,
                "scope": PROCESS_GPU_SCOPE,
                "reason": None if gpu_observed else (self._gpu_reason or "drm_fdinfo_unavailable"),
            }
        return {
            "measurement_origin": EXTERNAL_MEMORY_ORIGIN,
            "figures_summed": False,
            "main_memory": main_record,
            "gpu_memory": gpu_record,
        }


def _aggregate_main_memory(sessions: list[JsonObject]) -> JsonObject:
    peaks: list[JsonValue] = []
    samples = attempts = failures = 0
    clear_refs_all = bool(sessions)
    all_observed = bool(sessions)
    reason: str | None = "no_scored_sessions" if not sessions else None
    for item in sessions:
        main = require_object(item["main_memory"], "session main memory")
        clear_refs_all &= main["clear_refs_reset_applied"] is True
        samples += require_integer(main["sample_count"], 0, MAXIMUM_COUNTER, "main sample count")
        attempts += require_integer(main["attempt_count"], 0, MAXIMUM_COUNTER, "main attempt count")
        failures += require_integer(main["failure_count"], 0, MAXIMUM_COUNTER, "main failure count")
        value = main["value_bytes"]
        valid = value if main["status"] == "observed" and type(value) is int and value > 0 else None
        all_observed &= valid is not None
        peaks.append(valid)
        if main["reason"] is not None:
            reason = str(main["reason"])
    observed = [val for val in peaks if type(val) is int and val > 0]
    maximum = max(observed) if clear_refs_all and all_observed and observed else None
    return {
        "status": "observed" if maximum is not None else "unknown",
        "value_bytes": maximum,
        "per_session_bytes": peaks,
        "clear_refs_reset_applied": clear_refs_all,
        "sample_count": samples,
        "attempt_count": attempts,
        "failure_count": failures,
        "scope": STEADY_MAIN_SCOPE,
        "reason": None if maximum is not None else (reason or "vmhwm_unavailable"),
    }


def _aggregate_gpu_memory(sessions: list[JsonObject]) -> JsonObject:
    peaks: list[JsonValue] = []
    samples = attempts = failures = 0
    peak_total: int | None = None
    peak_vram: int | None = None
    peak_gtt: int | None = None
    poll_ns = 1 if sessions else DEFAULT_GPU_POLL_INTERVAL_NS
    final_poll_all = bool(sessions)
    all_observed = bool(sessions)
    reason: str | None = "no_scored_sessions" if not sessions else None
    for item in sessions:
        gpu = require_object(item["gpu_memory"], "session gpu memory")
        session_poll = require_integer(
            gpu["polling_interval_ns"], 1, MAXIMUM_GPU_POLL_INTERVAL_NS, "gpu polling interval"
        )
        poll_ns = max(poll_ns, session_poll)
        final_poll_all &= gpu["final_poll_attempted"] is True
        samples += require_integer(gpu["sample_count"], 0, MAXIMUM_COUNTER, "gpu sample count")
        attempts += require_integer(gpu["attempt_count"], 0, MAXIMUM_COUNTER, "gpu attempt count")
        failures += require_integer(gpu["failure_count"], 0, MAXIMUM_COUNTER, "gpu failure count")
        value = gpu["value_bytes"]
        vram = gpu["vram_bytes"]
        gtt = gpu["gtt_bytes"]
        valid = (
            value
            if gpu["status"] == "observed"
            and type(value) is int
            and value > 0
            and type(vram) is int
            and type(gtt) is int
            else None
        )
        all_observed &= valid is not None
        peaks.append(valid)
        if valid is not None and (peak_total is None or valid >= peak_total):
            peak_total, peak_vram, peak_gtt = valid, int(str(vram)), int(str(gtt))
        if gpu["reason"] is not None:
            reason = str(gpu["reason"])
    observed = final_poll_all and all_observed and peak_total is not None and samples > 0
    return {
        "status": "observed" if observed else "unknown",
        "value_bytes": peak_total if observed else None,
        "vram_bytes": peak_vram if observed else None,
        "gtt_bytes": peak_gtt if observed else None,
        "per_session_bytes": peaks,
        "polling_interval_ns": poll_ns,
        "final_poll_attempted": final_poll_all,
        "client_ids_deduplicated": True,
        "sample_count": samples,
        "attempt_count": attempts,
        "failure_count": failures,
        "scope": PROCESS_GPU_SCOPE,
        "reason": None if observed else (reason or "drm_fdinfo_unavailable"),
    }


def aggregate_session_memory(sessions: list[JsonObject], *, is_gpu_route: bool) -> JsonObject:
    """Report separate maxima across all scored sessions, retaining per-session peaks."""
    if len(sessions) > MAXIMUM_SCORED_SESSIONS:
        raise BenchmarkError(
            "BENCH_MEMORY_OBSERVATION", "session memory list exceeds maximum scored sessions"
        )
    return {
        "measurement_origin": EXTERNAL_MEMORY_ORIGIN,
        "figures_summed": False,
        "main_memory": _aggregate_main_memory(sessions),
        "gpu_memory": _aggregate_gpu_memory(sessions) if is_gpu_route else None,
    }


__all__ = [
    "DEFAULT_GPU_POLL_INTERVAL_NS",
    "EXTERNAL_MEMORY_ORIGIN",
    "MAXIMUM_GPU_POLL_INTERVAL_NS",
    "PROCESS_GPU_SCOPE",
    "STEADY_MAIN_SCOPE",
    "ProcessDrmSample",
    "SteadyStepMemoryObserver",
    "aggregate_session_memory",
    "read_process_drm_devices",
    "read_process_drm_memory",
    "read_process_high_water",
    "reset_process_high_water",
]
