"""Results-level external hardware device and probe cache binding for preview results reading."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from kamerton_benchmark.hardware_limits.hardware_device_specs import load_theoretical_device
from kamerton_benchmark.hardware_limits.task_limits import (
    SELECTION_SCHEMA,
    DeviceLimits,
    load_device_limits,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_exact_fields,
    require_object,
    require_string,
)
from kamerton_benchmark.publication.public_rows.machine_reference import MachineReferenceBinding
from kamerton_benchmark.runtime.git_runner import SHA1_OBJECT_ID_PATTERN

RESULTS_PROBE_EVIDENCE_SCHEMA: Final = "kamerton.hardware-probe-evidence/v1"
_PROBE_EVIDENCE_FIELDS: Final = frozenset({"schema", "results_commit", "device_id", "targets"})
_TARGET_EVIDENCE_FIELDS: Final = frozenset({"cache_bytes", "probe_report_sha256s"})
_KNOWN_TARGETS: Final = frozenset({"CPU", "GPU"})
_SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}\Z", re.ASCII)


@dataclass(frozen=True, slots=True)
class ResultsHardwareContext:
    """External results-level hardware device spec ID and optional verified probe cache sizes."""

    device_id: str | None
    target_cache_bytes: Mapping[str, int | None] | None


def default_results_device_id(root: Path) -> str:
    """Resolve the single project test machine device_id from benchmarks/hardware/catalog.json."""
    try:
        catalog = load_json(root / "benchmarks/hardware/catalog.json", "hardware device catalog")
        groups = require_array(catalog.get("groups"), "hardware catalog groups")
    except BenchmarkError as error:
        raise ValueError(f"results hardware catalog is unavailable: {error}") from None
    ours = [
        require_object(group, "hardware catalog group")
        for group in groups
        if isinstance(group, dict) and group.get("id") == "ours"
    ]
    if len(ours) != 1:
        raise ValueError("hardware catalog must declare exactly one 'ours' machine group")
    devices = require_array(ours[0].get("devices"), "hardware catalog 'ours' devices")
    if len(devices) != 1:
        raise ValueError("hardware catalog 'ours' group must name exactly one device")
    return require_string(devices[0], "hardware catalog 'ours' device id")


def _resolve_verified_device_id(root: Path, hardware_device_id: str | None) -> str:
    expected_device = (
        hardware_device_id if hardware_device_id is not None else default_results_device_id(root)
    )
    try:
        load_theoretical_device(
            root, Path("benchmarks/hardware/devices") / f"{expected_device}.json"
        )
    except BenchmarkError as error:
        raise ValueError(f"results hardware device is invalid: {error}") from None
    return expected_device


def _parse_target_evidence(raw: JsonValue, target: str) -> int | None:
    entry = require_object(raw, f"hardware probe target {target}")
    require_exact_fields(entry, _TARGET_EVIDENCE_FIELDS, f"hardware probe target {target}")
    raw_cache = entry["cache_bytes"]
    if raw_cache is not None and (type(raw_cache) is not int or raw_cache < 1):
        raise ValueError(f"hardware probe {target} cache_bytes must be a positive integer or null")
    digests = [
        require_string(item, f"hardware probe {target} report digest")
        for item in require_array(
            entry["probe_report_sha256s"], f"hardware probe {target} report digests"
        )
    ]
    if any(_SHA256_PATTERN.fullmatch(digest) is None for digest in digests):
        raise ValueError(f"hardware probe {target} report digest must be lowercase SHA-256")
    if len(digests) != len(set(digests)):
        raise ValueError(f"hardware probe {target} report digests must not repeat")
    if raw_cache is not None and not digests:
        raise ValueError(
            f"hardware probe {target} cache_bytes requires at least one verified report digest"
        )
    if raw_cache is None and digests:
        raise ValueError(f"unprobed hardware target {target} must not list report digests")
    return raw_cache


def _load_probe_evidence_document(
    document: JsonObject,
    *,
    expected_revision: str,
    expected_device: str,
) -> dict[str, int | None]:
    require_exact_fields(document, _PROBE_EVIDENCE_FIELDS, "results hardware probe evidence")
    commit = require_string(document["results_commit"], "hardware probe evidence results_commit")
    if SHA1_OBJECT_ID_PATTERN.fullmatch(commit) is None or commit != expected_revision:
        raise ValueError("results hardware probe evidence results_commit differs from results pin")
    device_id = require_string(document["device_id"], "hardware probe evidence device_id")
    if device_id != expected_device:
        raise ValueError(
            "results hardware probe evidence device_id differs from bound hardware device"
        )
    targets = require_object(document["targets"], "hardware probe evidence targets")
    unknown = set(targets) - _KNOWN_TARGETS
    if unknown:
        raise ValueError(f"results hardware probe evidence has unknown target: {sorted(unknown)}")
    return {
        target: _parse_target_evidence(raw_entry, target) for target, raw_entry in targets.items()
    }


def _load_target_cache_bytes(
    root: Path,
    hardware_limits_path: Path,
    *,
    expected_revision: str,
    expected_device: str,
) -> dict[str, int | None]:
    if hardware_limits_path.is_symlink() or not hardware_limits_path.is_file():
        raise ValueError("results hardware limits must be a regular file")
    try:
        document = load_json(hardware_limits_path, "results hardware limits")
        schema = document.get("schema")
        if schema == SELECTION_SCHEMA:
            loaded: Mapping[str, DeviceLimits] = load_device_limits(root, hardware_limits_path)
            return {target: limits.cache_bytes for target, limits in loaded.items()}
        if schema == RESULTS_PROBE_EVIDENCE_SCHEMA:
            return _load_probe_evidence_document(
                document, expected_revision=expected_revision, expected_device=expected_device
            )
    except BenchmarkError as error:
        raise ValueError(f"results hardware limits selection is invalid: {error}") from None
    raise ValueError("unsupported results hardware limits schema")


def load_results_hardware_context(
    root: Path,
    *,
    expected_revision: str,
    hardware_device_id: str | None,
    hardware_limits_path: Path | None,
) -> ResultsHardwareContext:
    """Verify explicit results-level hardware device and optional probe evidence outside any row."""
    expected_device: str | None = None
    if hardware_device_id is not None or hardware_limits_path is not None:
        expected_device = _resolve_verified_device_id(root, hardware_device_id)
    target_cache_bytes: Mapping[str, int | None] | None = None
    if hardware_limits_path is not None:
        assert expected_device is not None
        target_cache_bytes = _load_target_cache_bytes(
            root,
            hardware_limits_path,
            expected_revision=expected_revision,
            expected_device=expected_device,
        )
    return ResultsHardwareContext(device_id=expected_device, target_cache_bytes=target_cache_bytes)


def export_hardware_probe_evidence(
    root: Path,
    selection_path: Path,
    *,
    results_commit: str,
    hardware_device_id: str | None = None,
) -> JsonObject:
    """Build portable privacy-clean probe cache evidence directly from a verified selection."""
    if SHA1_OBJECT_ID_PATTERN.fullmatch(results_commit) is None:
        raise ValueError("results commit must be a full lowercase Git commit ID")
    expected_device = _resolve_verified_device_id(root, hardware_device_id)
    if selection_path.is_symlink() or not selection_path.is_file():
        raise ValueError("results hardware limits must be a regular file")
    try:
        loaded = load_device_limits(root, selection_path)
    except BenchmarkError as error:
        raise ValueError(f"results hardware limits selection is invalid: {error}") from None
    targets: dict[str, JsonValue] = {}
    for target in sorted(loaded):
        limits = loaded[target]
        cache_bytes = limits.cache_bytes
        digests: list[JsonValue] = (
            [*sorted({rung.report_sha256 for rung in limits.rungs})]
            if cache_bytes is not None
            else []
        )
        targets[target] = {
            "cache_bytes": cache_bytes,
            "probe_report_sha256s": digests,
        }
    return {
        "schema": RESULTS_PROBE_EVIDENCE_SCHEMA,
        "results_commit": results_commit,
        "device_id": expected_device,
        "targets": targets,
    }


def binding_for_document(
    document: JsonObject, root: Path, context: ResultsHardwareContext
) -> MachineReferenceBinding | None:
    """Build the external MachineReferenceBinding for one public result row."""
    if "machine_reference" not in document:
        return None
    expected_device = (
        context.device_id if context.device_id is not None else default_results_device_id(root)
    )
    if context.target_cache_bytes is None:
        return MachineReferenceBinding(device_id=expected_device)
    route = document.get("route")
    target = str(route.get("target", "")).upper() if isinstance(route, dict) else ""
    cache_bytes = context.target_cache_bytes.get(target)
    return MachineReferenceBinding(device_id=expected_device, cache_bytes=cache_bytes)


__all__ = [
    "RESULTS_PROBE_EVIDENCE_SCHEMA",
    "ResultsHardwareContext",
    "binding_for_document",
    "default_results_device_id",
    "export_hardware_probe_evidence",
    "load_results_hardware_context",
]
