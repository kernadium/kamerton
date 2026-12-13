"""Live host-readiness observations, separate from artifact replay."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_object,
)
from ..storage.queue_authority import machine_lock
from .power_policy import observe_mains

READINESS_SCHEMA = "kamerton.benchmark-readiness/v1"
_LOAD_WARNING_MILLI = 1_500
_TEMPERATURE_WARNING_MILLICELSIUS = 80_000
_MINIMUM_PLAUSIBLE_MILLICELSIUS = -100_000
_MAXIMUM_PLAUSIBLE_MILLICELSIUS = 250_000
_MEMINFO_FIELD_COUNT = 3
_CLIENT_NAMES = frozenset({"chrome", "chromium", "firefox", "ollama"})


def observe_readiness(
    *,
    sys_root: Path = Path("/sys"),
    proc_root: Path = Path("/proc"),
    logical_cpu_count: int | None = None,
    estimated_memory_bytes: int | None = None,
) -> JsonObject:
    cpu_count = logical_cpu_count or os.cpu_count() or 1
    warnings: list[JsonValue] = []
    mains = _observe_mains(sys_root)
    mains_warning = _mains_warning(mains)
    if mains_warning is not None:
        warnings.append(mains_warning)
    load = _observe_load(proc_root)
    observed_load = load["load_average_1m_milli"]
    if isinstance(observed_load, int) and observed_load >= _LOAD_WARNING_MILLI:
        warnings.append(
            _warning(
                "external_load",
                "warning",
                effect="development_warning_only",
                applicability="host",
                observed=str(observed_load),
                threshold=(
                    "load_average_1m_milli < 1500; recorded candidate, not selected fitness"
                ),
                source="linux_proc_loadavg_MEAS-FITNESS_recorded_candidate",
            )
        )
    temperature = _observe_temperature(sys_root)
    if temperature["maximum_millicelsius"] is not None:
        maximum = temperature["maximum_millicelsius"]
        if isinstance(maximum, int) and maximum >= _TEMPERATURE_WARNING_MILLICELSIUS:
            warnings.append(
                _warning(
                    "temperature",
                    "warning",
                    effect="development_warning_only",
                    applicability="cpu",
                    observed=str(maximum),
                    threshold="maximum_millicelsius < 80000",
                    source="linux_sysfs_thermal_MEAS-FITNESS_recorded_candidate",
                )
            )
    clients = _observe_competing_clients(proc_root)
    if clients:
        warnings.append(
            _warning(
                "competing_clients",
                "warning",
                effect="development_warning_only",
                applicability="host",
                observed=",".join(clients),
                threshold="none from bounded client-name set",
                source="linux_proc_comm_MEAS-FITNESS_recorded_candidate",
            )
        )
    memory = _observe_memory(proc_root, estimated_memory_bytes)
    warnings.append(_memory_warning(memory))
    return {
        "benchmark_fitness_claim": "none",
        "development_execution_allowed": True,
        "logical_cpu_count": cpu_count,
        "observations": {
            "competing_client_names": list(clients),
            "load": load,
            "mains": mains,
            "memory": memory,
            "temperature": temperature,
        },
        "orchestration_only": True,
        "predicate_status": "development_observation_using_recorded_candidates",
        "publication_eligible": False,
        "resource_expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
        "run_mode": "development",
        "schema": READINESS_SCHEMA,
        "warnings": warnings,
    }


def _mains_warning(mains: JsonObject) -> JsonObject | None:
    if mains["status"] == "online":
        return None
    return _warning(
        "mains_power",
        "warning" if mains["status"] == "offline" else "information",
        effect="development_warning_only",
        applicability="host",
        observed=str(mains["status"]),
        threshold=(
            "sysfs type Mains, USB, or USB_PD with online in {1, 2}, "
            "or readable power_supply without a system battery"
        ),
        source="linux_sysfs_power_supply",
    )


def _memory_warning(memory: JsonObject) -> JsonObject:
    return _warning(
        "memory_capacity",
        "warning" if memory["status"] == "insufficient" else "information",
        effect="development_warning_only",
        applicability="host",
        observed=str(memory["status"]),
        threshold=(
            "MemAvailable compared with an unauthenticated development plan hint; diagnostic only"
        ),
        source="linux_proc_meminfo_untrusted_development_plan_hint",
    )


def _observe_mains(sys_root: Path) -> JsonObject:
    mains = observe_mains(sys_root)
    supplies = [
        require_object(supply, "mains supply")
        for supply in require_array(mains["supplies"], "mains supplies")
    ]
    online = sum(1 for supply in supplies if supply["value"] in (1, 2))
    return {
        "exact_mains_count": len(supplies),
        "online_exact_mains_count": online,
        "status": mains["status"],
    }


def _observe_load(proc_root: Path) -> JsonObject:
    text = _read_text(proc_root / "loadavg")
    if text is None:
        return {"load_average_1m_milli": None, "status": "unassessable"}
    try:
        load_1m = float(text.split(maxsplit=1)[0])
        observed = round(load_1m * 1000)
    except ValueError, IndexError:
        return {"load_average_1m_milli": None, "status": "unassessable"}
    return {"load_average_1m_milli": observed, "status": "observed"}


def _observe_temperature(sys_root: Path) -> JsonObject:
    thermal_root = sys_root / "class" / "thermal"
    values: list[int] = []
    try:
        zones = sorted(thermal_root.glob("thermal_zone*"))
    except OSError:
        zones = []
    for zone in zones[:128]:
        text = _read_text(zone / "temp")
        if text is None:
            continue
        try:
            temperature = int(text)
        except ValueError:
            continue
        if _MINIMUM_PLAUSIBLE_MILLICELSIUS <= temperature <= _MAXIMUM_PLAUSIBLE_MILLICELSIUS:
            values.append(temperature)
    return {
        "maximum_millicelsius": max(values) if values else None,
        "status": "observed" if values else "unassessable",
        "zone_count": len(values),
    }


def _observe_memory(proc_root: Path, estimated: int | None) -> JsonObject:
    text = _read_text(proc_root / "meminfo")
    available: int | None = None
    if text is not None:
        for line in text.splitlines():
            fields = line.split()
            if (
                len(fields) == _MEMINFO_FIELD_COUNT
                and fields[0] == "MemAvailable:"
                and fields[2] == "kB"
            ):
                with suppress(ValueError):
                    available = int(fields[1]) * 1024
                break
    status = (
        "unassessable"
        if available is None or estimated is None
        else "sufficient"
        if available >= estimated
        else "insufficient"
    )
    return {
        "estimated_memory_bytes": estimated,
        "expectation_status": "not_authenticated_development_plan_hint_diagnostic_only",
        "mem_available_bytes": available,
        "status": status,
    }


def _observe_competing_clients(proc_root: Path) -> tuple[str, ...]:
    names: set[str] = set()
    try:
        processes = sorted(path for path in proc_root.iterdir() if path.name.isdecimal())
    except OSError:
        processes = []
    current_process = str(os.getpid())
    for process in processes[:32768]:
        if process.name == current_process:
            continue
        name = _read_text(process / "comm")
        if name in _CLIENT_NAMES:
            names.add(name)
    return tuple(sorted(names))


def _read_text(path: Path) -> str | None:
    try:
        serialized = read_regular_file(path)
        return serialized.decode("utf-8", errors="strict").strip()
    except BenchmarkError, UnicodeDecodeError:
        return None


def _warning(
    category: str,
    severity: str,
    **details: str,
) -> JsonObject:
    return {
        "applicability": details["applicability"],
        "category": category,
        "effect": details["effect"],
        "observed": details["observed"],
        "severity": severity,
        "source": details["source"],
        "threshold": details["threshold"],
    }


@contextmanager
def measurement_lock(
    required: bool = True, *, path: Path | None = None
) -> Iterator[JsonObject | None]:
    """Shared mounted candidate, also claimable by external acceptance owners."""
    if not required:
        yield None
        return
    with machine_lock(path) as record:
        yield record


def verify_readiness_brackets(root: Path, raw: JsonObject) -> None:
    brackets = require_array(raw["readiness_brackets"], "readiness brackets")
    pairs = require_array(raw["pairs"], "pairs")
    if len(brackets) != len(pairs) + 2 or brackets[0] != raw["readiness"]:
        raise BenchmarkError("BENCH_READINESS_REPLAY", "readiness bracket count/scope differs")
    for index in range(len(pairs)):
        if brackets[index + 1] != load_json(
            root / "readiness" / f"pair-{index:02d}.json", "between-pair readiness", canonical=True
        ):
            raise BenchmarkError("BENCH_READINESS_REPLAY", "between-pair readiness differs")
    if raw["measurement_lock"] != load_json(root / "measurement-lock.json", "lock", canonical=True):
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "retained lock identity differs")


__all__ = ["READINESS_SCHEMA", "measurement_lock", "observe_readiness", "verify_readiness_brackets"]
