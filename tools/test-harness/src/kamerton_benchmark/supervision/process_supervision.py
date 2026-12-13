# source-exception: rules=SOURCE_MODULE_SIZE; reason=Joined supervision; owner=Python harness
"""Linux bounded pipe drains and joined descendant cleanup, without launch policy."""

from __future__ import annotations

import ctypes
import os
import resource
import selectors
import signal
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_integer,
    require_object,
)
from ..machine import exclusive_gpu, measurement_fitness
from ..publication.child_observation import ChildAffinityObserver
from ..streams import MAXIMUM_STREAM_BYTES
from .worker_guard import EXEC_STATUS_FLOOR_BYTES

_LINUX_PR_SET_CHILD_SUBREAPER = 36
_SAMPLER_INTERVAL_NS = 1_000_000_000
MAXIMUM_DEVICE_COUNT = 32
_MAXIMUM_COUNTER_BYTES = 65_536
_PERCENT_DENOMINATOR = 100
_CPU_ACCOUNTING_SCOPE = "kernel_wait_accounted_tree_not_exhaustive_descendant_observation"
_MAXIMUM_CGROUP_DEPTH = 64
_MINIMUM_INTERVAL_SAMPLES = 2
_MAXIMUM_ENVIRONMENT_SENSORS = 64  # Diagnostic memory bound, not a fitness ceiling.
_MAXIMUM_SENSOR_VALUES = 8
_MAXIMUM_SENSOR_TEXT = 1024
_GUARD_READY_STATUS_BYTES = 1 + EXEC_STATUS_FLOOR_BYTES
_GUARD_STATUS_LIMIT_BYTES = _GUARD_READY_STATUS_BYTES + 2  # Failure marker or malformed tail.


def counter_text(path: Path) -> str:
    with path.open("r", encoding="ascii") as source:
        text = source.read(_MAXIMUM_COUNTER_BYTES + 1)
    if len(text) > _MAXIMUM_COUNTER_BYTES:
        raise ValueError("counter exceeds its diagnostic read bound")
    return text.strip()


def graphics_cards(sys_root: Path) -> list[Path]:
    """Shared bounded DRM inventory; missing and unreadable stay distinct to callers."""
    cards = sorted(
        path
        for path in (sys_root / "class/drm").iterdir()
        if path.name.startswith("card") and path.name[4:].isdecimal()
    )
    if len(cards) > MAXIMUM_DEVICE_COUNT:
        raise ValueError("graphics inventory exceeds diagnostic observer bound")
    return cards


def _quota_limit(current: Path, cgroup_root: Path) -> Fraction | None:
    try:
        quota, period_text = counter_text(current / "cpu.max").split()
    except FileNotFoundError:
        # Kernel cgroup-v2 cpu.max exists only on non-root cgroups.
        if (
            current == cgroup_root
            and "cpu" in counter_text(cgroup_root / "cgroup.controllers").split()
        ):
            return None
        raise
    period = int(period_text)
    if period <= 0:
        raise ValueError("quota period must be positive")
    if quota == "max":
        return None
    limit = Fraction(int(quota), period)
    if limit <= 0:
        raise ValueError("quota must be positive")
    return limit


def effective_cpu_capacity(
    proc_root: Path = Path("/proc"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> tuple[tuple[int, ...], Fraction | None]:
    """Only Linux unified-cgroup cpu.max and inherited affinity are supported."""
    affinity: tuple[int, ...] = ()
    try:
        affinity = tuple(sorted(os.sched_getaffinity(0)))
        rows = counter_text(proc_root / "self/cgroup").splitlines()
        if len(rows) != 1 or not rows[0].startswith("0::/") or not affinity:
            return affinity, None
        parts = Path(rows[0][3:]).parts[1:]
        if len(parts) > _MAXIMUM_CGROUP_DEPTH or any(part in {"..", "."} for part in parts):
            return affinity, None
        capacity = Fraction(len(affinity))
        current = cgroup_root.joinpath(*parts)
        while True:
            limit = _quota_limit(current, cgroup_root)
            if limit is not None:
                capacity = min(capacity, limit)
            if current == cgroup_root:
                return affinity, capacity
            current = current.parent
    except OSError, ValueError:
        return affinity, None


def _children_cpu_ns() -> int | None:
    try:
        usage = resource.getrusage(resource.RUSAGE_CHILDREN)
        total = round((usage.ru_utime + usage.ru_stime) * 1_000_000_000)
        return total if total >= 0 else None
    except OSError, ValueError, OverflowError:
        return None


class UtilizationSampler:
    """One isolated worker's joined child tree, not unrelated controller children."""

    def __init__(
        self,
        *,
        sys_root: Path = Path("/sys"),
        enabled: bool = True,
        observe_gpu: bool = True,
    ) -> None:
        self.child_affinity = ChildAffinityObserver()
        self._sys_root = sys_root
        self._enabled = enabled
        self._observe_gpu = observe_gpu
        self._affinity, self._capacity = effective_cpu_capacity() if enabled else ((), None)
        self._cpu_before = _children_cpu_ns() if enabled else None
        self._owned_root_reaped = False
        self._started_ns = time.monotonic_ns()
        self._next_ns = self._started_ns + _SAMPLER_INTERVAL_NS
        self._sampler_cpu_ns = 0
        self._gpu: dict[str, list[int] | None] = {}
        self._devices: dict[str, str | None] = {}
        self._gpu_scan_failed = False
        self._environment: JsonObject = {
            "poll_count": 0,
            "profile_values": [],
            "profile_assessable": True,
            "mains_online_throughout": True,
            "sensors": [],
            "sensor_inventory_complete": True,
            "interpretation": "interval_diagnostics_not_temperature_or_clock_gates",
        }
        self._sensor_values: dict[str, JsonObject] = {}
        if enabled:
            self._observe_environment()

    def owned_root_reaped(self) -> None:
        """Only the isolated worker's joined engine root establishes wait accounting."""
        self._owned_root_reaped = True
        self.child_affinity.reaped()

    def poll(self) -> None:
        self.child_affinity.poll()
        if not self._enabled:
            return
        now = time.monotonic_ns()
        if now < self._next_ns:
            return
        self._next_ns = now + _SAMPLER_INTERVAL_NS
        started = time.process_time_ns()
        try:
            self._observe_environment()
            if not self._observe_gpu:
                return
            exclusive_gpu.require_exclusive_gpu_access("machine-wide GPU busy-percent observation")
            cards = graphics_cards(self._sys_root)
            present: set[str] = set()
            for card in cards:
                identity = f"{card.name}/gpu_busy_percent"
                present.add(identity)
                if identity not in self._gpu and len(self._gpu) >= 2 * MAXIMUM_DEVICE_COUNT:
                    self._gpu_scan_failed = True
                    continue
                device = card / "device"
                try:
                    binding = (
                        f"{device.resolve(strict=True)}|{(device / 'driver').resolve(strict=True)}"
                    )
                except OSError:
                    self._devices[identity] = None
                    self._gpu[identity] = None
                    continue
                previous = self._devices.setdefault(identity, binding)
                if previous != binding:
                    self._gpu[identity] = None
                self._observe_counter(identity, device / "gpu_busy_percent")
            for missing in self._gpu.keys() - present:
                self._gpu[missing] = None
        except OSError, ValueError:
            self._gpu_scan_failed = True
        finally:
            self._sampler_cpu_ns += time.process_time_ns() - started

    def _observe_counter(self, identity: str, path: Path) -> None:
        try:
            value = int(counter_text(path))
            if not 0 <= value <= _PERCENT_DENOMINATOR:
                raise ValueError("busy percentage is outside its domain")
            totals = self._gpu.setdefault(identity, [0, 0])
            if totals is not None:
                totals[0] += value
                totals[1] += 1
        except OSError, ValueError:
            self._gpu[identity] = None

    def _observe_environment(self) -> None:
        observed = measurement_fitness.diagnostic_environment(
            self._sys_root, include_gpu=self._observe_gpu
        )
        self._environment["poll_count"] = (
            require_integer(self._environment["poll_count"], 0, 1 << 53, "poll count") + 1
        )
        profile = require_object(observed["power_profile"], "power profile")
        values = require_array(self._environment["profile_values"], "profiles")
        value = profile["value"]
        if not isinstance(value, str) or len(value) > _MAXIMUM_SENSOR_TEXT:
            self._environment["profile_assessable"] = False
        elif value not in values:
            if len(values) < _MAXIMUM_SENSOR_VALUES:
                values.append(value)
                values.sort(key=str)
            else:
                self._environment["profile_assessable"] = False
        if require_object(observed["mains"], "mains")["status"] != "online":
            self._environment["mains_online_throughout"] = False
        sensors = require_array(observed["sensors"], "sensors")
        if len(sensors) > _MAXIMUM_ENVIRONMENT_SENSORS:
            self._environment["sensor_inventory_complete"] = False
        for value in sensors[:_MAXIMUM_ENVIRONMENT_SENSORS]:
            self._observe_sensor(require_object(value, "sensor"))
        self._environment["sensors"] = list(self._sensor_values.values())

    def _observe_sensor(self, sensor: JsonObject) -> None:
        name = str(sensor["source"])
        if (
            name not in self._sensor_values
            and len(self._sensor_values) >= _MAXIMUM_ENVIRONMENT_SENSORS
        ):
            self._environment["sensor_inventory_complete"] = False
            return
        row = self._sensor_values.setdefault(
            name, {"source": name, "sample_count": 0, "values": [], "complete": True}
        )
        values = require_array(row["values"], "sensor values")
        current = sensor["value"]
        row["sample_count"] = require_integer(row["sample_count"], 0, 1 << 53, "sensor count") + 1
        if isinstance(current, str) and len(current) > _MAXIMUM_SENSOR_TEXT:
            row["complete"] = False
        elif current not in values:
            if len(values) < _MAXIMUM_SENSOR_VALUES:
                values.append(current)
            else:
                row["complete"] = False

    def finish(self) -> JsonObject:
        """Called after the stop clock, after every owned descendant has been joined."""
        if self._enabled:
            self._observe_environment()
        wall_ns = time.monotonic_ns() - self._started_ns
        after = _children_cpu_ns() if self._enabled else None
        affinity, capacity = effective_cpu_capacity() if self._enabled else ((), None)
        cpu_ns = (
            after - self._cpu_before
            if after is not None and self._cpu_before is not None and after >= self._cpu_before
            else None
        )
        assessable = (
            cpu_ns is not None
            and self._owned_root_reaped
            and wall_ns >= _SAMPLER_INTERVAL_NS
            and capacity is not None
            and (affinity, capacity) == (self._affinity, self._capacity)
        )
        devices: list[JsonValue] = [
            {
                "counter": identity,
                "device_driver_identity": self._devices.get(identity),
                "status": "observed"
                if totals and totals[1] >= _MINIMUM_INTERVAL_SAMPLES
                else "unassessable",
                "percent_sum": totals[0]
                if totals and totals[1] >= _MINIMUM_INTERVAL_SAMPLES
                else None,
                "sample_count": totals[1]
                if totals and totals[1] >= _MINIMUM_INTERVAL_SAMPLES
                else 0,
            }
            for identity, totals in sorted(self._gpu.items())
        ]
        return {
            "schema": "kamerton.benchmark-utilization-diagnostic/v1",
            "measurement_claim": "none",
            "publication_eligible": False,
            "interpretation": "warning_context_not_kernel_performance_proof",
            "sampler_interval_ns": _SAMPLER_INTERVAL_NS,
            "sampler_counter_read_cpu_ns": self._sampler_cpu_ns,
            "perturbation_status": "unqualified_in_window_observer_no_subtraction",
            "observer_mode": "enabled" if self._enabled else "disabled_qualification_control",
            "owned_root_reaped": self._owned_root_reaped,
            "gpu_window_status": "interval_samples"
            if devices
            and all(
                value is not None and value[1] >= _MINIMUM_INTERVAL_SAMPLES
                for value in self._gpu.values()
            )
            else "insufficient_or_unavailable_samples",
            "affinity": list(self._affinity),
            "effective_cpu_ratio": str(self._capacity) if self._capacity is not None else None,
            "cpu_status": "observed" if assessable else "unassessable",
            "process_tree_cpu_ns": cpu_ns,
            "wall_ns": max(0, wall_ns),
            "cpu_basis_points": int(Fraction(cpu_ns * 10_000, wall_ns) / capacity)
            if assessable and cpu_ns is not None and capacity is not None
            else None,
            "cpu_source": "linux_joined_child_rusage_user_plus_system_including_exec_guard",
            "cpu_accounting_scope": _CPU_ACCOUNTING_SCOPE,
            "cpu_total_status": "unassessable",
            "cpu_basis_points_scope": "wait_accounted_fraction_not_complete_tree_utilization",
            "gpu_scope": "device_wide_not_process_attributed",
            "gpu_status": "observed"
            if devices
            and not self._gpu_scan_failed
            and all(
                value is not None and value[1] >= _MINIMUM_INTERVAL_SAMPLES
                for value in self._gpu.values()
            )
            else "unassessable",
            "gpu_counters": devices,
            "environment_diagnostics": self._environment,
            "unsupported_counters": "non_unified_cgroup_and_non_amdgpu_busy_counters",
        }


def enable_subreaper() -> None:
    """The controller must also adopt descendants if its worker itself crashes."""
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_LINUX_PR_SET_CHILD_SUBREAPER, 1) != 0:
        raise BenchmarkError("BENCH_DESCENDANT_CLEANUP", "Linux subreaper could not be enabled")


class GuardExecStatus:
    """Private guard floor/error pipe: ready plus exec-close admits post-exec readings."""

    def __init__(self) -> None:
        self.read_fd, self.write_fd = os.pipe2(os.O_CLOEXEC | os.O_NONBLOCK)
        self._status = b""
        self._closed = False

    def spawned(self) -> None:
        os.close(self.write_fd)
        self.write_fd = -1

    def started(self) -> bool:
        while not self._closed and len(self._status) < _GUARD_STATUS_LIMIT_BYTES:
            try:
                status = os.read(self.read_fd, _GUARD_STATUS_LIMIT_BYTES)
                self._closed = not status
                self._status = (self._status + status)[:_GUARD_STATUS_LIMIT_BYTES]
            except BlockingIOError:
                break
        return (
            self._closed
            and len(self._status) == _GUARD_READY_STATUS_BYTES
            and self._status[:1] == b"R"
        )

    def floor_kb(self) -> int | None:
        return int.from_bytes(self._status[1:], "big") if self.started() else None

    def close(self) -> None:
        for descriptor in (self.read_fd, self.write_fd):
            if descriptor >= 0:
                os.close(descriptor)


class ProcessObservations(NamedTuple):
    poll: Callable[[set[int]], None] = lambda _pids: None
    reaped: Callable[[int, resource.struct_rusage], None] = lambda _pid, _usage: None


_NO_PROCESS_OBSERVATIONS = ProcessObservations()


def _observe_before_reap(
    process: subprocess.Popen[bytes],
    selector: selectors.BaseSelector,
    reaped: Callable[[int, resource.struct_rusage], None],
    observe: Callable[[], None],
) -> bool:
    # Observe the still-owned PID before wait4 can remove it; never query a reused PID.
    observe()
    return reap_process(process, reaped) is None or bool(selector.get_map())


def drain_bounded(
    process: subprocess.Popen[bytes],
    timeout_seconds: float,
    cancelled: Callable[[], bool] = lambda: False,
    observe: Callable[[], None] = lambda: None,
    process_observations: ProcessObservations = _NO_PROCESS_OBSERVATIONS,
) -> tuple[bytes, bytes, str, set[int]]:
    if process.stdout is None or process.stderr is None:
        raise BenchmarkError("BENCH_ENGINE_LAUNCH", "engine pipes were not established")
    selector = selectors.DefaultSelector()
    streams = {process.stdout.fileno(): bytearray(), process.stderr.fileno(): bytearray()}
    for stream in (process.stdout, process.stderr):
        os.set_blocking(stream.fileno(), False)
        selector.register(stream, selectors.EVENT_READ)
    deadline = time.monotonic() + timeout_seconds
    tracked: set[int] = {process.pid}
    outcome = "completed"
    # Pipe EOF can precede exit (including /bin/true's final teardown). Keep the
    # original deadline/cancellation active until both streams and child finish.
    while _observe_before_reap(process, selector, process_observations.reaped, observe):
        current = _descendants_of(os.getpid())
        tracked.update(current)
        process_observations.poll(current)
        _reap_tracked(tracked, process.pid, process_observations.reaped)
        if cancelled():
            outcome = "cancelled"
            break
        # Descendants can hold inherited pipes after the root exits; unfinished
        # drainage remains bounded by the same engine deadline.
        if time.monotonic() >= deadline:
            outcome = "timed_out"
            break
        for key, _events in selector.select(timeout=0.02):
            if _read_available(selector, key, streams):
                outcome = "overflow"
                break
        if outcome == "overflow":
            break
    selector.close()
    if outcome != "completed":
        _signal_tracked(process.pid, tracked, signal.SIGTERM)
    return (
        bytes(streams[process.stdout.fileno()]),
        bytes(streams[process.stderr.fileno()]),
        outcome,
        tracked,
    )


def _read_available(
    selector: selectors.BaseSelector,
    key: selectors.SelectorKey,
    streams: dict[int, bytearray],
) -> bool:
    try:
        chunk = os.read(key.fd, 65_536)
    except BlockingIOError:
        return False
    if not chunk:
        selector.unregister(key.fileobj)
        return False
    destination = streams[key.fd]
    remaining = MAXIMUM_STREAM_BYTES - len(destination)
    destination.extend(chunk[:remaining])
    return len(chunk) > remaining


CLEAN_DESCENDANTS_STATUS = "linux_subreaper_procfs_no_survivor_observed"
TERMINATED_DESCENDANTS_STATUS = "linux_subreaper_procfs_survivors_terminated"
CLEANUP_FAILED_STATUS = "linux_subreaper_procfs_cleanup_failed"


def has_clean_descendants(response: JsonObject | None) -> bool:
    """Return whether cleanup observed zero live descendants without needing termination."""
    return (
        response is not None
        and response.get("descendant_cleanup_status") == CLEAN_DESCENDANTS_STATUS
    )


def descendants_are_gone(response: JsonObject | None, *, allow_cancelled: bool = False) -> bool:
    """Return whether cleanup proved zero live descendants remain (terminated on timeout/cancel)."""
    if response is None:
        return False
    status = response.get("descendant_cleanup_status")
    if status == CLEAN_DESCENDANTS_STATUS:
        return True
    allowed_codes = (
        {"BENCH_SESSION_TIMEOUT", "BENCH_CANCELLED"}
        if allow_cancelled
        else {"BENCH_SESSION_TIMEOUT"}
    )
    return (
        response.get("kind") in {"session_terminal", "error"}
        and response.get("status") == "failed"
        and response.get("code") in allowed_codes
        and status == TERMINATED_DESCENDANTS_STATUS
    )


def terminate_descendants(
    process: subprocess.Popen[bytes],
    tracked: set[int],
    *,
    terminate: bool,
    observe_reaped: Callable[[int, resource.struct_rusage], None] = lambda _pid, _usage: None,
) -> str:
    tracked.update(_descendants_of(os.getpid()))
    _reap_tracked(tracked, process.pid, observe_reaped)
    survivors = _alive_descendants(tracked)
    had_survivor = bool(survivors - {process.pid})
    for signal_number, budget in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 5.0)):
        survivors = _alive_descendants(tracked | _descendants_of(os.getpid()))
        if signal_number == signal.SIGTERM and not (
            terminate or reap_process(process, observe_reaped) is None or had_survivor
        ):
            continue
        if (
            signal_number == signal.SIGKILL
            and not survivors
            and reap_process(process, observe_reaped) is not None
        ):
            continue
        _signal_tracked(process.pid, tracked | survivors, signal_number)
        deadline = time.monotonic() + budget
        while time.monotonic() < deadline:
            reap_process(process, observe_reaped)
            _reap_tracked(tracked, process.pid, observe_reaped)
            tracked.update(_descendants_of(os.getpid()))
            if reap_process(process, observe_reaped) is not None and not _alive_descendants(
                tracked
            ):
                break
            time.sleep(0.01)
    reap_process(process, observe_reaped)
    _reap_tracked(tracked, process.pid, observe_reaped)
    if _alive_descendants(tracked | _descendants_of(os.getpid())):
        return CLEANUP_FAILED_STATUS
    return TERMINATED_DESCENDANTS_STATUS if had_survivor else CLEAN_DESCENDANTS_STATUS


def _signal_tracked(process_group: int, pids: set[int], signal_number: signal.Signals) -> None:
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(process_group, signal_number)
    for pid in sorted(pids):
        if pid != os.getpid():
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal_number)


def _proc_parents() -> dict[int, int]:
    parents: dict[int, int] = {}
    try:
        entries = os.scandir("/proc")
    except OSError as caught_error:
        raise BenchmarkError(
            "BENCH_DESCENDANT_CLEANUP", "Linux procfs is unavailable for descendant tracking"
        ) from caught_error
    with entries:
        for entry in entries:
            if not entry.name.isdecimal():
                continue
            try:
                text = Path(entry.path, "stat").read_text(encoding="ascii")
                close = text.rfind(")")
                parents[int(entry.name)] = int(text[close + 2 :].split(maxsplit=2)[1])
            except OSError, ValueError, IndexError:
                continue
    return parents


def _descendants_from_roots(roots: set[int], parents: dict[int, int]) -> set[int]:
    descendants: set[int] = set()
    changed = True
    while changed:
        changed = False
        for pid, ppid in parents.items():
            if pid not in descendants and (ppid in roots or ppid in descendants):
                descendants.add(pid)
                changed = True
    return descendants


def _descendants_of(parent: int) -> set[int]:
    return _descendants_from_roots({parent}, _proc_parents())


def process_descendants(parent: int) -> set[int]:
    """Return all live transitive descendants of parent observed in /proc."""
    return _descendants_of(parent)


def worker_engine_pids(monitor_pid: int) -> set[int]:
    """Return live engine process-tree PIDs beneath a worker_monitor -> worker pair."""
    parents = _proc_parents()
    workers = {pid for pid, ppid in parents.items() if ppid == monitor_pid}
    if not workers:
        return set()
    return _descendants_from_roots(workers, parents)


def _alive_descendants(pids: set[int]) -> set[int]:
    live: set[int] = set()
    for pid in pids - {os.getpid()}:
        path = Path(f"/proc/{pid}/stat")
        try:
            text = path.read_bytes()
            state = text[text.rfind(b")") + 2 :].split()[0]
        except FileNotFoundError, ProcessLookupError:
            continue
        except OSError, IndexError:
            # An unreadable observed process is not evidence that it has exited.
            live.add(pid)
            continue
        if state not in {b"Z", b"X", b"x"}:
            live.add(pid)
    return live


def reap_process(
    process: subprocess.Popen[bytes],
    observe_reaped: Callable[[int, resource.struct_rusage], None],
) -> int | None:
    """The supervisor alone reaps its root; Popen sees the retained returncode thereafter."""
    if process.returncode is None:
        try:
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
        except ChildProcessError as error:
            raise BenchmarkError(
                "BENCH_DESCENDANT_CLEANUP", "engine root reaped outside its supervisor"
            ) from error
        if pid:
            process.returncode = os.waitstatus_to_exitcode(status)
            observe_reaped(pid, usage)
    return process.returncode


def _reap_tracked(
    pids: set[int],
    excluded: int,
    observe_reaped: Callable[[int, resource.struct_rusage], None],
) -> None:
    for pid in tuple(pids):
        if pid == excluded:
            continue
        try:
            reaped, _status, usage = os.wait4(pid, os.WNOHANG)
            if reaped:
                observe_reaped(reaped, usage)
                pids.discard(pid)
        except ChildProcessError:
            # A live descendant is not necessarily our child yet. Only an
            # actually absent proc entry may be dropped before adoption.
            try:
                Path(f"/proc/{pid}").stat()
            except FileNotFoundError, ProcessLookupError:
                pids.discard(pid)
            except OSError:
                pass
