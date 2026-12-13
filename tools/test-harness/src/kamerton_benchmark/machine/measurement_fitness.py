"""Explicit fitness boundary observations; unavailable sensors never become healthy readings."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import cast

from ..comparison.identity import PYTORCH_ENGINE_ID, pytorch_device_identity
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    require_string,
)
from ..measurement.measurement_parameters import (
    decimal_parameter,
    disabled_fitness_checks,
    effective_fitness,
    fitness_overrides,
)
from ..runtime.registered_runtime import has_registered_runtime
from ..runtime.routes import admitted_julia_route
from ..storage.queue_authority import observe_held_lock
from ..supervision import process_supervision
from .exclusive_gpu import require_exclusive_gpu_access
from .measurement_cpu import recorded_processor_use_complaint
from .power_policy import observe_mains, observe_sensor
from .readiness import observe_readiness

_PHYSICAL_TARGETS: dict[tuple[str, str | None], str] = {
    ("cpu", None): "cpu",
    ("gpu", None): "gpu",
    ("hip", None): "gpu",
    ("rocm", None): "gpu",
    ("cpu", "julia_machine_cpu_tuple"): "cpu",
    ("cpu", "dotnet_rid"): "cpu",
    ("cpu", "torch_cpu_capability"): "cpu",
    ("gpu", "hip_gcn_arch_name"): "gpu",
    ("hip", "hip_gcn_arch_name"): "gpu",
    ("gpu", "torch_gcn_arch_name"): "gpu",
    ("rocm", "torch_gcn_arch_name"): "gpu",
    ("gpu", "jax_compute_capability"): "gpu",
    ("cpu", "jax_cpu_device_tuple"): "cpu",
    ("cpu", "iree_local_task_device_tuple"): "cpu",
    ("gpu", "iree_hal_device_tuple"): "gpu",
    ("native", "julia_machine_cpu_tuple"): "cpu",
    ("native", "hip_gcn_arch_name"): "gpu",
}


def named_route_key(execution: JsonObject) -> tuple[str, str, str]:
    """Join a session plan to its display row without conflating CPU and GPU backends."""
    engine = require_string(execution["engine_id"], "engine id")
    backend = require_string(execution["backend_id"], "backend id")
    if engine == "julia":
        route = admitted_julia_route(engine, execution)
        device = "CPU" if route.runs_on_host_cpu else "GPU"
    else:
        device = physical_target(execution).upper()
    return engine, backend, device


def physical_target(execution: JsonObject, route: JsonObject | None = None) -> str:
    """Classify the authenticated route identity without rewriting its wire target."""
    wire_target = require_string(execution["target_id"], "wire target")
    if wire_target == "native" and not has_registered_runtime(str(execution.get("engine_id"))):
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "native route lacks registered identity")
    if wire_target == "rocm" and (
        execution.get("engine_id"),
        execution.get("backend_id"),
        execution.get("provider_id"),
        execution.get("device_id"),
    ) != ("python_pytorch", "pytorch", "torch", "gpu0"):
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "ROCm target differs from the PyTorch route")
    scheme = None if route is None else route.get("target_identity_scheme")
    comparison_scheme = scheme == "torch_cpu_capability" or (
        scheme is not None and execution.get("engine_id") == PYTORCH_ENGINE_ID
    )
    if comparison_scheme and scheme != pytorch_device_identity(execution).scheme:
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "PyTorch physical target scheme differs")
    target = _PHYSICAL_TARGETS.get((wire_target, None if scheme is None else str(scheme)))
    if target is None:
        raise BenchmarkError("BENCH_ROUTE_IDENTITY", "physical route identity is unknown")
    if route is not None:
        allowed_targets = {wire_target, target} if wire_target == "native" else {wire_target}
        if (
            (
                wire_target == "native"
                and any(
                    field not in route
                    for field in ("target_id", "status", "backend_id", "provider_id", "device_id")
                )
            )
            or ("target_id" in route and route["target_id"] not in allowed_targets)
            or ("status" in route and route["status"] != "implemented")
            or any(
                field in route and route[field] != execution.get(field)
                for field in ("engine_id", "backend_id", "provider_id", "device_id")
            )
        ):
            raise BenchmarkError("BENCH_ROUTE_IDENTITY", "physical route identity is unbound")
    return target


def observe_fitness(
    execution: JsonObject,
    binding: JsonObject,
    lock: JsonObject,
    *,
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
) -> JsonObject:
    readiness = observe_readiness(sys_root=sys_root, proc_root=proc_root)
    observations = require_object(readiness["observations"], "readiness observations")
    observations["power_profile"] = observe_sensor(
        sys_root / "class/platform-profile/platform-profile-0/profile", numeric=False
    )
    # This selects TOTAL system load before starting, not subtraction or an
    # after-run gate on the benchmark's own one-minute load contribution.
    require_object(observations["load"], "system load")["basis"] = (
        "linux_proc_loadavg_total_system_before_only"
    )
    observations["temperature"] = _cpu_temperature(sys_root)
    observations["mains"] = observe_mains(sys_root)
    governors = [
        observe_sensor(path, numeric=False)
        for path in sorted(
            (sys_root / "devices/system/cpu/cpufreq").glob("policy*/scaling_governor")
        )
    ]
    observations["cpu_governors"] = cast(list[JsonValue], governors)
    route = (
        require_object(binding["route"], "authenticated physical route")
        if "route" in binding
        else None
    )
    gpu: JsonObject = {"applicable": physical_target(execution, route) == "gpu"}
    if gpu["applicable"]:
        require_exclusive_gpu_access("GPU measurement fitness observation")
        selected = require_string(binding["gpu_device_path"], "explicit GPU device sysfs path")
        path = Path(selected)
        if (
            not path.is_absolute()
            or ".." in path.parts
            or not path.resolve().is_relative_to(sys_root.resolve())
        ):
            raise BenchmarkError("BENCH_FITNESS_DEVICE", "GPU observation escapes its sysfs root")
        gpu["busy_percent"] = observe_sensor(path / "gpu_busy_percent")
        gpu["resolved_device_identity"] = str(path.resolve())
        temperatures = sorted((path / "hwmon").glob("hwmon*/temp1_input"))
        gpu["edge_millicelsius"] = (
            observe_sensor(temperatures[0])
            if len(temperatures) == 1
            else {"status": "unassessable", "value": None}
        )
        # KFD is kernel-owned accelerator ownership, unlike heuristic process names.
        # The ordinary boundary counts all clients; measurement scopes out its own tree.
        gpu["competing_accelerator_processes"] = observe_kfd_clients(sys_root)
        gpu["clock"] = observe_sensor(path / "pp_dpm_sclk", numeric=False)
    observations["cpu_clocks"] = [
        observe_sensor(path)
        for path in sorted(
            (sys_root / "devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq")
        )
    ]
    return {
        "schema": "kamerton.benchmark-fitness-boundary/v1",
        "host": observations,
        "gpu": gpu,
        "lock": observe_held_lock(lock),
        "publication_eligible": False,
        "policy_selection": "unselected_MEAS_FITNESS",
    }


# Complaint codes by the threshold they belong to; a check switched off ignores them all, so a
# missing sensor no longer stops the run either. The lock, identity and power profile are no
# threshold of this kind and are always judged.
_CHECK_CODES: dict[str, frozenset[str]] = {
    "cpu_busy_percent_max": frozenset({"cpu_busy_exceeded", "cpu_busy_unassessable"}),
    "gpu_busy_percent_max": frozenset({"busy_percent_exceeded", "busy_percent_unassessable"}),
    "competing_accelerator_processes_max": frozenset(
        {
            "competing_accelerator_processes_exceeded",
            "competing_accelerator_processes_unassessable",
        }
    ),
    "load_average_1m_max": frozenset({"load_exceeded", "load_unassessable"}),
}


def split_switched_off(codes: list[str], thresholds: JsonObject) -> tuple[list[str], list[str]]:
    """Complaint codes still counted, and those of a check recorded as switched off."""
    off = {
        code for name in disabled_fitness_checks(thresholds) for code in _CHECK_CODES.get(name, ())
    }
    return [code for code in codes if code not in off], sorted(
        {code for code in codes if code in off}
    )


def assess_fitness(
    before: JsonObject, after: JsonObject, recorded: JsonObject, *, check_start: bool = True
) -> JsonObject:
    thresholds = effective_fitness(recorded)
    complaints: list[str] = []
    for boundary in (before, after):
        if require_object(boundary["lock"], "observed live lock").get("valid") is not True:
            complaints.append("lock_identity_invalid")
        host = require_object(boundary["host"], "host boundary")
        _power_limits(host, thresholds, complaints)
        if check_start and boundary is before:
            if "cpu_busy_percent_max" in thresholds:
                complaint = recorded_processor_use_complaint(
                    host,
                    decimal_parameter(thresholds["cpu_busy_percent_max"], "CPU busy"),
                )
                if complaint is not None:
                    complaints.append(complaint)
            else:
                load = require_object(host["load"], "load")
                _limit(
                    load["load_average_1m_milli"],
                    thresholds["load_average_1m_max"],
                    1000,
                    "load",
                    complaints,
                )
        mains = require_object(host["mains"], "mains")
        if thresholds["mains_required"] and mains["status"] != "online":
            complaints.append(
                "mains_unassessable" if mains["status"] == "unassessable" else "battery"
            )
        gpu = require_object(boundary["gpu"], "GPU boundary")
        if gpu["applicable"]:
            _gpu_limits(gpu, thresholds, complaints, before=check_start and boundary is before)
    if before["lock"] != after["lock"]:
        complaints.append("lock_identity_changed")
    _gpu_identity(before, after, complaints)
    complaints, switched_off = split_switched_off(complaints, recorded)
    return {
        "assessable": not any("unassessable" in code for code in complaints),
        "satisfies_explicit_unselected_thresholds": not complaints,
        "complaint_codes": cast(list[JsonValue], sorted(set(complaints))),
        **(
            {
                "overridden_checks": fitness_overrides(recorded),
                "switched_off_complaint_codes": cast(list[JsonValue], switched_off),
            }
            if fitness_overrides(recorded)
            else {}
        ),
        "thresholds": recorded,
        "before": before,
        "after": after,
        "publication_eligible": False,
    }


def pair_fitness(
    pair: JsonObject, thresholds: JsonObject, session_fitness: JsonObject
) -> JsonObject:
    """Combine pair boundaries, session complaints and per-sample environment checks."""
    fitness = assess_fitness(
        require_object(pair["before"], "before boundary"),
        require_object(pair["after"], "after boundary"),
        thresholds,
        check_start=False,
    )
    complaints = require_array(fitness["complaint_codes"], "fitness complaints")
    complaints.extend(require_array(session_fitness["complaint_codes"], "session complaints"))
    for arm in ("A", "B"):
        for item in require_array(pair[arm], "samples"):
            environment = require_object(item, "sample").get("environment_diagnostics")
            complaints.extend(
                assess_environment(
                    require_object(environment, "environment") if environment is not None else None,
                    thresholds["power_profile"],
                    mains_checked=mains_checked(thresholds),
                )
            )
    fitness["complaint_codes"] = cast(list[JsonValue], sorted({str(value) for value in complaints}))
    fitness["assessable"] = fitness["assessable"] and not any(
        "unassessable" in str(code) for code in complaints
    )
    fitness["satisfies_explicit_unselected_thresholds"] = not complaints
    return fitness


def _gpu_limits(
    gpu: JsonObject, thresholds: JsonObject, complaints: list[str], *, before: bool
) -> None:
    limits = [("competing_accelerator_processes", "competing_accelerator_processes_max", 1)]
    if before:
        limits.append(("busy_percent", "gpu_busy_percent_max", 1))
    for name, threshold, scale in limits:
        row = require_object(gpu[name], "GPU sensor")
        _limit(row["value"], thresholds[threshold], scale, name, complaints)


def _limit(
    value: JsonValue, threshold: JsonValue, scale: int, code: str, complaints: list[str]
) -> None:
    if type(value) is not int:
        complaints.append(code + "_unassessable")
    elif Decimal(value) / scale > decimal_parameter(threshold, code):
        complaints.append(code + "_exceeded")


def _cpu_temperature(root: Path) -> JsonObject:
    sensors: list[JsonObject] = []
    for device in sorted((root / "class/hwmon").glob("hwmon*")):
        if observe_sensor(device / "name", numeric=False)["value"] != "k10temp":
            continue
        sensors.extend(
            observe_sensor(label.with_name(label.name.replace("_label", "_input")))
            for label in sorted(device.glob("temp*_label"))
            if observe_sensor(label, numeric=False)["value"] in {"Tctl", "Tdie"}
        )
    values = [row["value"] for row in sensors if isinstance(row["value"], int)]
    return {
        "maximum_millicelsius": max(values) if values else None,
        "status": "observed" if values else "unassessable",
        "source": "k10temp_Tctl_Tdie",
        "sensors": cast(list[JsonValue], sensors),
    }


def observe_kfd_clients(root: Path, owned_process_ids: frozenset[int] = frozenset()) -> JsonObject:
    """Observe machine-wide KFD accelerator clients; requires exclusive GPU access."""
    require_exclusive_gpu_access("machine-wide KFD client observation")
    path = root / "class/kfd/kfd/proc"
    try:
        clients = sorted(entry.name for entry in path.iterdir() if entry.name.isdecimal())
        excluded = [pid for pid in clients if int(pid) in owned_process_ids]
        return {
            "status": "observed",
            "value": len(clients) - len(excluded),
            "process_ids": cast(list[JsonValue], clients),
            "excluded_own_process_ids": cast(list[JsonValue], excluded),
            "source": str(path),
            "scope": "observed_KFD_clients_excluding_observed_own_tree",
        }
    except OSError:
        return {"status": "unassessable", "value": None, "source": str(path)}


def diagnostic_environment(root: Path, *, include_gpu: bool = True) -> JsonObject:
    """Actual machine-wide interval sources (GPU sensors require exclusive GPU access)."""
    if include_gpu:
        require_exclusive_gpu_access("machine-wide GPU diagnostic environment observation")
    sensors = list(require_array(_cpu_temperature(root)["sensors"], "CPU sensors"))
    sensors.extend(
        observe_sensor(path)
        for path in sorted((root / "devices/system/cpu/cpufreq").glob("policy*/scaling_cur_freq"))
    )
    if include_gpu:
        sensors.extend(
            observe_sensor(path)
            for path in sorted(
                (root / "class/drm").glob("card[0-9]*/device/hwmon/hwmon*/temp1_input")
            )
        )
        sensors.extend(
            observe_sensor(path, numeric=False)
            for path in sorted((root / "class/drm").glob("card[0-9]*/device/pp_dpm_sclk"))
        )
        for hwmon_dir in sorted((root / "class/drm").glob("card[0-9]*/device/hwmon/hwmon*")):
            for power_name in ("power1_average", "power1_input"):
                power_path = hwmon_dir / power_name
                if power_path.exists():
                    sensors.append(observe_sensor(power_path))
                    break
    return {
        "power_profile": observe_sensor(
            root / "class/platform-profile/platform-profile-0/profile", numeric=False
        ),
        "mains": observe_mains(root),
        "sensors": sensors,
    }


# Closed 15 non-integrity host-condition fitness reason IDs that keep a timed point's time
# under the "machine state check failed" label, paired with their curated plain-English causes
# shared by label details and second-attempt reasons. Lock, GPU-identity, and --fitness-check
# override failures are deliberately excluded and remain refused with no time.
MACHINE_STATE_CHECK_CAUSES: Mapping[str, str] = {
    "fitness_cpu_busy_exceeded": "host CPU busy exceeded the limit",
    "fitness_cpu_busy_unassessable": "host CPU busy could not be measured",
    "fitness_busy_percent_exceeded": "GPU busy exceeded the limit",
    "fitness_busy_percent_unassessable": "GPU busy could not be measured",
    "fitness_competing_accelerator_processes_exceeded": "other GPU programs were running",
    "fitness_competing_accelerator_processes_unassessable": (
        "other GPU programs could not be counted"
    ),
    "fitness_load_exceeded": "host load average exceeded the limit",
    "fitness_load_unassessable": "host load average could not be measured",
    "fitness_battery": "machine was not on mains power",
    "fitness_mains_unassessable": "mains power could not be measured",
    "fitness_power_profile_changed": "power profile differed from the recorded one",
    "fitness_power_profile_unassessable": "power profile could not be measured",
    "fitness_in_window_power_unassessable": "power state could not be measured during timing",
    "fitness_in_window_mains_not_online_or_unassessable": (
        "mains power was lost or could not be measured during timing"
    ),
    "fitness_in_window_power_profile_changed_or_unassessable": (
        "power profile changed or could not be measured during timing"
    ),
}
KEEP_TIME_FITNESS_REASONS: frozenset[str] = frozenset(MACHINE_STATE_CHECK_CAUSES)


def ordered_machine_state_check_failures(reasons: Sequence[str]) -> tuple[str, ...]:
    """Return closed machine-state failure codes in canonical list order (no duplicates)."""
    normalized: set[str] = set()
    for raw in reasons:
        token = raw.strip()
        if not token:
            continue
        if token in MACHINE_STATE_CHECK_CAUSES:
            normalized.add(token)
        else:
            prefixed = f"fitness_{token}"
            if prefixed in MACHINE_STATE_CHECK_CAUSES:
                normalized.add(prefixed)
    return tuple(code for code in MACHINE_STATE_CHECK_CAUSES if code in normalized)


def format_machine_state_check_causes(reasons: Sequence[str]) -> str | None:
    """Format closed machine-state failure tokens in canonical order joined by '; '."""
    phrases = [
        MACHINE_STATE_CHECK_CAUSES[code] for code in ordered_machine_state_check_failures(reasons)
    ]
    return "; ".join(phrases) if phrases else None


def fitness_failures_allow_keeping_time(
    fitness_failures: Sequence[str], *, fit: bool, has_overrides: bool
) -> bool:
    """True when machine fitness passed or failed solely on closed non-integrity host checks."""
    if fit:
        return True
    if has_overrides or not fitness_failures:
        return False
    return all(code in KEEP_TIME_FITNESS_REASONS for code in fitness_failures)


def changed_fitness_failures(thresholds: JsonObject) -> list[str]:
    """Report reasons naming every changed check: such a result is never publishable."""
    return ["fitness_check_changed_" + name for name in sorted(fitness_overrides(thresholds))]


def mains_checked(thresholds: JsonObject) -> bool:
    """False only when the plan records the mains check as changed by the developer."""
    return "mains_required" not in fitness_overrides(thresholds)


def assess_environment(
    value: JsonObject | None, profile: JsonValue, *, mains_checked: bool = True
) -> list[str]:
    """Power stays assessable and unchanged at every recorded interval."""
    if value is None or value.get("poll_count", 0) == 0:
        return ["in_window_power_unassessable"]
    failures: list[str] = []
    if mains_checked and value.get("mains_online_throughout") is not True:
        failures.append("in_window_mains_not_online_or_unassessable")
    if value.get("profile_values") != [profile] or value.get("profile_assessable") is not True:
        failures.append("in_window_power_profile_changed_or_unassessable")
    return failures


def _power_limits(host: JsonObject, thresholds: JsonObject, complaints: list[str]) -> None:
    profile = require_object(host["power_profile"], "observed power profile")
    if profile["value"] is None:
        complaints.append("power_profile_unassessable")
    elif profile["value"] != thresholds["power_profile"]:
        complaints.append("power_profile_changed")


def _gpu_identity(before: JsonObject, after: JsonObject, complaints: list[str]) -> None:
    first, last = require_object(before["gpu"], "GPU"), require_object(after["gpu"], "GPU")
    if first["applicable"] != last["applicable"]:
        complaints.append("gpu_applicability_changed")
    if not first["applicable"]:
        return
    if first["resolved_device_identity"] != last["resolved_device_identity"]:
        complaints.append("gpu_device_changed")


def measurement_boundary(
    execution: JsonObject, binding: JsonObject, lock: JsonObject | None
) -> JsonObject:
    if lock is None:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "boundary without shared ownership")
    boundary = observe_fitness(execution, binding, lock)
    gpu = require_object(boundary["gpu"], "GPU boundary")
    if gpu["applicable"]:
        gpu["competing_accelerator_processes"] = observe_kfd_clients(
            Path("/sys"),
            frozenset({os.getpid(), *process_supervision._descendants_of(os.getpid())}),
        )
    return boundary


__all__ = [
    "KEEP_TIME_FITNESS_REASONS",
    "MACHINE_STATE_CHECK_CAUSES",
    "assess_environment",
    "assess_fitness",
    "changed_fitness_failures",
    "diagnostic_environment",
    "fitness_failures_allow_keeping_time",
    "format_machine_state_check_causes",
    "mains_checked",
    "measurement_boundary",
    "named_route_key",
    "observe_fitness",
    "observe_kfd_clients",
    "observe_mains",
    "observe_sensor",
    "ordered_machine_state_check_failures",
    "pair_fitness",
    "physical_target",
    "split_switched_off",
]
