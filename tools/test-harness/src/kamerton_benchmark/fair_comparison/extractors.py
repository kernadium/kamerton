"""Extractors for fair-comparison benchmark reporting fields.

Project framework/runtime versions, physical cores and compute threads,
separate external main and GPU memory observations, and stated design
reasons from measurement reports and result bundles without fabricating
missing observations.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

from ..forward_session.thread_use import BASIS as THREAD_USE_BASIS
from ..forward_session.thread_use import SCOPE as THREAD_USE_SCOPE
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_exact_fields,
    require_integer,
    require_object,
    require_string,
)
from ..publication.same_computation import extract_thread_controls
from ..storage.store_io import load_owned_json
from .design_reasons import design_reason_from_mapping
from .external_memory import extract_external_memory

_MAXIMUM_CORES = 1 << 20
_MAXIMUM_THREAD_USE_CPUS = 4096
_MAXIMUM_THREAD_USE_INTERVALS = 8
_MAXIMUM_RESOLUTION_NS = (1 << 53) - 1
_REQUIRED_THREAD_FIELDS = 3
_THREAD_USE_SOURCE = "proc_pid_stat_utime_plus_stime_clock_ticks"
_THREAD_USE_UNAVAILABLE_REASON = "an_interval_lacks_its_engine_cpu_observation"
_THREAD_USE_DECIMAL = re.compile(r"^[0-9]+(?:[.][0-9]{1,3})?\Z", re.ASCII)
_THREAD_USE_CPULIST = re.compile(r"^[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*\Z", re.ASCII)
_OBSERVED_THREAD_USE_FIELDS = frozenset(
    {
        "status",
        "median_threads_used",
        "interval_threads_used",
        "intervals",
        "basis",
        "scope",
        "source",
        "resolution_ns",
        "cpu_set",
    }
)
_UNAVAILABLE_THREAD_USE_FIELDS = _OBSERVED_THREAD_USE_FIELDS | {"reason"}
_THREAD_USE_CPU_SET_FIELDS = frozenset({"cpus", "cpu_count"})
_NO_VERSIONS_REASON = (
    "no runtime or toolchain version metadata was recorded in the report or bundle"
)
_NO_THREADS_REASON = (
    "no machine core count, engine CPU set, or thread-control observation was recorded in this run"
)


def _load_optional_bundle_json(bundle: Path, relative: str) -> JsonObject | None:
    try:
        return load_owned_json(bundle, bundle / relative, f"bundle metadata ({relative})")
    except BenchmarkError as error:
        if isinstance(error.__cause__, FileNotFoundError):
            return None
        raise
    except OSError as error:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_BUNDLE",
            f"cannot open owned bundle metadata {relative!r}: {error}",
        ) from error


def _parse_version_list(raw: JsonValue, label: str) -> list[JsonValue]:
    entries = require_array(raw, label)
    components: list[JsonValue] = []
    for index, item in enumerate(entries):
        entry = require_object(item, f"{label}[{index}]")
        name = require_string(entry.get("name"), f"{label}[{index}].name")
        version = require_string(entry.get("version"), f"{label}[{index}].version")
        components.append({"name": name, "version": version})
    return components


def _parse_packages(raw: JsonValue) -> list[JsonValue]:
    if isinstance(raw, dict):
        components: list[JsonValue] = []
        for name in sorted(raw):
            pkg_name = require_string(name, "packages key")
            pkg_version = require_string(raw[name], f"packages[{pkg_name!r}]")
            components.append({"name": pkg_name, "version": pkg_version})
        return components
    if isinstance(raw, list):
        return _parse_version_list(raw, "packages")
    raise BenchmarkError("BENCH_FAIR_COMPARISON_VERSIONS", "packages must be an object or array")


def _merge_components(*groups: list[JsonValue]) -> list[JsonValue]:
    by_name: dict[str, str] = {}
    for group in groups:
        for item in group:
            entry = require_object(item, "version component")
            name = require_string(entry["name"], "component.name")
            version = require_string(entry["version"], "component.version")
            previous = by_name.get(name)
            if previous is not None and previous != version:
                raise BenchmarkError(
                    "BENCH_FAIR_COMPARISON_VERSIONS",
                    f"conflicting versions for component {name!r}: {previous!r} vs {version!r}",
                )
            by_name[name] = version
    return [{"name": name, "version": by_name[name]} for name in sorted(by_name)]


def _versions_from_runtime_identity(identity: JsonObject) -> JsonObject | None:
    raw_runtime = identity.get("runtime")
    if raw_runtime is None:
        raw_runtime = identity.get("engine_id")
    runtime = (
        None if raw_runtime is None else require_string(raw_runtime, "runtime_identity.runtime")
    )
    raw_version = identity.get("runtime_version")
    runtime_version = (
        None
        if raw_version is None
        else require_string(raw_version, "runtime_identity.runtime_version")
    )
    groups: list[list[JsonValue]] = []
    if "packages" in identity and identity["packages"] is not None:
        groups.append(_parse_packages(identity["packages"]))
    if "runtime_attestation" in identity and identity["runtime_attestation"] is not None:
        groups.append(_parse_version_list(identity["runtime_attestation"], "runtime_attestation"))
    if "producer" in identity and identity["producer"] is not None:
        producer = require_object(identity["producer"], "runtime_identity.producer")
        if "toolchain" in producer and producer["toolchain"] is not None:
            groups.append(
                _parse_version_list(producer["toolchain"], "runtime_identity.producer.toolchain")
            )
    components = _merge_components(*groups)
    if runtime_version is None and not components:
        return None
    return {
        "status": "recorded",
        "source": "route_identity.runtime_identity",
        "runtime": runtime,
        "runtime_version": runtime_version,
        "components": components,
        "reason": None,
    }


def _versions_from_toolchain(producer: JsonObject, source: str) -> JsonObject | None:
    if "toolchain" not in producer or producer["toolchain"] is None:
        return None
    components = _merge_components(
        _parse_version_list(producer["toolchain"], f"{source}.toolchain")
    )
    if not components:
        return None
    raw_engine = producer.get("engine_id")
    raw_version = producer.get("engine_version")
    runtime = None if raw_engine is None else require_string(raw_engine, f"{source}.engine_id")
    runtime_version = (
        None if raw_version is None else require_string(raw_version, f"{source}.engine_version")
    )
    return {
        "status": "recorded",
        "source": source,
        "runtime": runtime,
        "runtime_version": runtime_version,
        "components": components,
        "reason": None,
    }


def _versions_from_report(report: JsonObject) -> JsonObject | None:
    raw_route = report.get("route_identity")
    if raw_route is not None:
        route_identity = require_object(raw_route, "route_identity")
        raw_build = route_identity.get("build_configuration")
        if raw_build is not None:
            build_cfg = require_object(raw_build, "route_identity.build_configuration")
            raw_runtime = build_cfg.get("runtime_identity")
            if raw_runtime is not None:
                parsed = _versions_from_runtime_identity(
                    require_object(raw_runtime, "runtime_identity")
                )
                if parsed is not None:
                    return parsed
        raw_route_producer = route_identity.get("producer")
        if raw_route_producer is not None:
            parsed = _versions_from_toolchain(
                require_object(raw_route_producer, "route_identity.producer"),
                "route_identity.producer.toolchain",
            )
            if parsed is not None:
                return parsed
    raw_producer = report.get("producer")
    if raw_producer is not None:
        return _versions_from_toolchain(
            require_object(raw_producer, "report.producer"), "report.producer.toolchain"
        )
    return None


def _versions_from_bundle(bundle: Path) -> JsonObject | None:
    for relative in ("preparation/outputs/report.json", "capabilities/outputs/capability.json"):
        payload = _load_optional_bundle_json(bundle, relative)
        if payload is None or payload.get("producer") is None:
            continue
        parsed = _versions_from_toolchain(
            require_object(payload["producer"], f"bundle:{relative} producer"),
            f"bundle:{relative}",
        )
        if parsed is not None:
            return parsed
    return None


def extract_framework_versions(
    report: JsonObject | None, *, bundle: Path | None = None
) -> JsonObject:
    """Extract framework and runtime versions from a report or bundle."""
    parsed = _versions_from_report(report) if report is not None else None
    if parsed is None and bundle is not None:
        parsed = _versions_from_bundle(bundle)
    if parsed is not None:
        return parsed
    return {
        "status": "not_recorded",
        "source": None,
        "runtime": None,
        "runtime_version": None,
        "components": [],
        "reason": _NO_VERSIONS_REASON,
    }


def _configured_thread_controls(bundle: Path | None) -> JsonObject | None:
    if bundle is None:
        return None
    binding = _load_optional_bundle_json(bundle, "binding.json")
    if binding is None or binding.get("same_computation") is None:
        return None
    return extract_thread_controls(binding["same_computation"])


def _extract_machine_counts(report: JsonObject | None) -> tuple[int | None, int | None]:
    if report is None or report.get("machine") is None:
        return None, None
    machine = require_object(report["machine"], "machine")
    physical = (
        None
        if machine.get("physical_core_count") is None
        else require_integer(
            machine["physical_core_count"], 1, _MAXIMUM_CORES, "machine.physical_core_count"
        )
    )
    logical = (
        None
        if machine.get("logical_cpu_count") is None
        else require_integer(
            machine["logical_cpu_count"], 1, _MAXIMUM_CORES, "machine.logical_cpu_count"
        )
    )
    return physical, logical


def _extract_cpu_set(report: JsonObject | None) -> tuple[str | None, int | None, int | None]:
    if report is None or report.get("engine_cpu_set") is None:
        return None, None, None
    cpu_set = require_object(report["engine_cpu_set"], "engine_cpu_set")
    cpus = require_string(cpu_set.get("cpus"), "engine_cpu_set.cpus")
    cpu_count = require_integer(
        cpu_set.get("cpu_count"), 1, _MAXIMUM_CORES, "engine_cpu_set.cpu_count"
    )
    physical = (
        None
        if cpu_set.get("physical_core_count") is None
        else require_integer(
            cpu_set["physical_core_count"],
            1,
            _MAXIMUM_CORES,
            "engine_cpu_set.physical_core_count",
        )
    )
    return cpus, cpu_count, physical


def _validate_thread_use_cpu_set(raw: JsonValue) -> None:
    if raw is None:
        return
    cpu_set = require_object(raw, "engine_thread_use.cpu_set")
    require_exact_fields(cpu_set, _THREAD_USE_CPU_SET_FIELDS, "engine_thread_use.cpu_set")
    cpus = require_string(cpu_set["cpus"], "engine_thread_use.cpu_set.cpus")
    if _THREAD_USE_CPULIST.fullmatch(cpus) is None:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS",
            f"engine_thread_use.cpu_set.cpus has invalid cpulist {cpus!r}",
        )
    require_integer(
        cpu_set["cpu_count"], 1, _MAXIMUM_THREAD_USE_CPUS, "engine_thread_use.cpu_set.cpu_count"
    )


def _validate_thread_use_common(observed: JsonObject) -> None:
    if observed["basis"] != THREAD_USE_BASIS:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS", "engine_thread_use.basis differs from thread_use.BASIS"
        )
    if observed["scope"] != THREAD_USE_SCOPE:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS", "engine_thread_use.scope differs from thread_use.SCOPE"
        )
    if observed["source"] != _THREAD_USE_SOURCE:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS",
            f"engine_thread_use.source must be {_THREAD_USE_SOURCE!r}",
        )
    require_integer(
        observed["resolution_ns"], 1, _MAXIMUM_RESOLUTION_NS, "engine_thread_use.resolution_ns"
    )
    values = require_array(
        observed["interval_threads_used"], "engine_thread_use.interval_threads_used"
    )
    intervals = require_array(observed["intervals"], "engine_thread_use.intervals")
    if not (1 <= len(values) <= _MAXIMUM_THREAD_USE_INTERVALS) or len(values) != len(intervals):
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS",
            "engine_thread_use intervals and interval_threads_used must have matching length 1..8",
        )
    for index, item in enumerate(values):
        if item is not None and (
            not isinstance(item, str) or _THREAD_USE_DECIMAL.fullmatch(item) is None
        ):
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_THREADS",
                f"engine_thread_use.interval_threads_used[{index}] must be null or decimal text",
            )
    for index, item in enumerate(intervals):
        require_object(item, f"engine_thread_use.intervals[{index}]")
    _validate_thread_use_cpu_set(observed["cpu_set"])


def _extract_observed_threads(report: JsonObject | None) -> JsonObject | None:
    if report is None or report.get("engine_thread_use") is None:
        return None
    observed = require_object(report["engine_thread_use"], "engine_thread_use")
    if not observed:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS", "engine_thread_use must not be an empty object"
        )
    status = require_string(observed.get("status"), "engine_thread_use.status")
    if status == "observed":
        require_exact_fields(observed, _OBSERVED_THREAD_USE_FIELDS, "engine_thread_use")
        median = require_string(
            observed["median_threads_used"], "engine_thread_use.median_threads_used"
        )
        if _THREAD_USE_DECIMAL.fullmatch(median) is None:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_THREADS",
                "engine_thread_use.median_threads_used must be decimal text",
            )
    elif status == "unavailable":
        require_exact_fields(observed, _UNAVAILABLE_THREAD_USE_FIELDS, "engine_thread_use")
        if observed["median_threads_used"] is not None:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_THREADS",
                "unavailable engine_thread_use must have null median_threads_used",
            )
        if observed["reason"] != _THREAD_USE_UNAVAILABLE_REASON:
            raise BenchmarkError(
                "BENCH_FAIR_COMPARISON_THREADS",
                f"engine_thread_use.reason must be {_THREAD_USE_UNAVAILABLE_REASON!r}",
            )
    else:
        raise BenchmarkError(
            "BENCH_FAIR_COMPARISON_THREADS",
            f"engine_thread_use.status must be 'observed' or 'unavailable', got {status!r}",
        )
    _validate_thread_use_common(observed)
    return dict(observed)


def extract_compute_threads(report: JsonObject | None, *, bundle: Path | None = None) -> JsonObject:
    """Extract physical cores, allocated CPU set, thread controls, and observed thread use."""
    physical_cores, logical_cpus = _extract_machine_counts(report)
    allocated_cpus, allocated_cpu_count, allocated_physical = _extract_cpu_set(report)
    observed_threads = _extract_observed_threads(report)
    controls = _configured_thread_controls(bundle)
    all_physical = (
        allocated_physical == physical_cores
        if physical_cores is not None and allocated_physical is not None
        else None
    )
    missing: list[str] = []
    if physical_cores is None:
        missing.append("machine.physical_core_count")
    if allocated_cpus is None or allocated_cpu_count is None:
        missing.append("engine_cpu_set")
    if controls is None:
        missing.append("bundle binding.json same_computation")
    recorded = not missing
    reason = (
        None
        if recorded
        else _NO_THREADS_REASON
        if len(missing) == _REQUIRED_THREAD_FIELDS
        else f"incomplete compute-thread metadata; missing {', '.join(missing)}"
    )
    return {
        "status": "recorded" if recorded else "not_recorded",
        "machine_physical_core_count": physical_cores,
        "machine_logical_cpu_count": logical_cpus,
        "allocated_cpu_set": allocated_cpus,
        "allocated_cpu_count": allocated_cpu_count,
        "allocated_physical_core_count": allocated_physical,
        "all_physical_cores_allocated": all_physical,
        "configured_thread_controls": controls,
        "observed_engine_thread_use": observed_threads,
        "reason": reason,
    }


def extract_fair_comparison_context(
    report: JsonObject | None,
    *,
    device_kind: str,
    engine_id: str | None = None,
    design_reasons: Mapping[str, JsonObject] | None = None,
    bundle: Path | None = None,
) -> JsonObject:
    """Assemble the four non-timing fair-comparison disclosure fields for a training row."""
    resolved_reasons = (
        None
        if design_reasons is None
        else design_reason_from_mapping(design_reasons, "" if engine_id is None else engine_id)
    )
    return {
        "framework_versions": extract_framework_versions(report, bundle=bundle),
        "compute_threads": extract_compute_threads(report, bundle=bundle),
        "external_memory": extract_external_memory(report, device_kind=device_kind),
        "design_reasons": resolved_reasons,
    }


__all__ = [
    "extract_compute_threads",
    "extract_fair_comparison_context",
    "extract_framework_versions",
]
