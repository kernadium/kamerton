"""Hardware binding, runtime context, reason mapping, and probe-evidence export helpers."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from ..checksum_files import publish_file_once_at
from ..hardware_limits.host_discovery import discover_gpu_pci_ids, discover_hardware_device_spec
from ..hardware_limits.task_limits import load_device_limits
from ..hardware_limits.theoretical_limits import load_theoretical_device
from ..jsonio import (
    MAXIMUM_JSON_BYTES,
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    open_authenticated_directory,
    read_regular_file,
    require_string,
)
from ..publication.public_rows.export import RunContextInput, build_run_context
from ..publication.public_rows.measurement_validation import NOT_ATTEMPTED_AT_THIS_SIZE_REASON
from ..publication.public_rows.output_check import PYTORCH_ENGINE_IDS
from ..publication.public_rows.routes import PublicResultRoute
from ..training_timing import NOT_ATTEMPTED_AT_THIS_SIZE
from .selection import SHA1_COMMIT_PATTERN, CampaignOptions
from .stage_common import resolve_bundle_dir
from .state import STAGE_TRAIN_B16K
from .training_support import authoritative_training_entry

HARDWARE_PROBE_EVIDENCE_SCHEMA = "kamerton.hardware-probe-evidence/v1"
HARDWARE_PROBE_EVIDENCE_FILENAME = "hardware-probe-evidence.json"

_PUBLIC_VERSION_PREFIX = re.compile(
    r"^([0-9]+\.[0-9]+(?:\.[0-9]+)*(?:(?:a|b|rc)[0-9]+)?)", re.ASCII
)
_COMPLETED_BUNDLE_STATUSES = frozenset(
    {
        "succeeded",
        "completed",
        "stopped_at_step_safety_limit",
        "stopped_at_scored_run_budget",
    }
)
_OOM_ERROR_CODES = frozenset({"BENCH_ENGINE_OUT_OF_MEMORY", "BENCH_ENGINE_OOM"})
_UNSUPPORTED_ERROR_CODES = frozenset({"BENCH_ENGINE_UNSUPPORTED"})
_TIMEOUT_ERROR_CODES = frozenset(
    {
        "BENCH_ENGINE_TIMEOUT",
        "BENCH_SESSION_TIMEOUT",
        "BENCH_WORKER_TIMEOUT",
        "BENCH_POINT_WALL_LIMIT",
        "BENCH_SESSION_WALL",
        "BENCH_SESSION_CLEANUP_TIMEOUT",
    }
)


@dataclass(frozen=True, slots=True)
class ExportHardware:
    """Resolved optional hardware-device spec and verified probe selection paths for export."""

    device_path: Path | None
    limits_path: Path | None


def ensure_safe_export_dir(root: Path, directory: Path) -> Path:
    """Create and authenticate an export directory outside the repository checkout."""
    resolved_root = root.resolve(strict=True)
    target = directory.absolute()
    if target.is_symlink():
        raise BenchmarkError(
            "BENCH_EXPORT_LOCATION", f"export directory must not be symlink: {target}"
        )
    if target.is_relative_to(resolved_root) or (
        target.exists() and target.resolve(strict=True).is_relative_to(resolved_root)
    ):
        raise BenchmarkError(
            "BENCH_EXPORT_LOCATION", "export directory must be outside the repository checkout"
        )
    target.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or not target.is_dir():
        raise BenchmarkError("BENCH_EXPORT_LOCATION", f"export path is not a directory: {target}")
    resolved_target = target.resolve(strict=True)
    if resolved_target.is_relative_to(resolved_root):
        raise BenchmarkError(
            "BENCH_EXPORT_LOCATION", "export directory must be outside the repository checkout"
        )
    return resolved_target


def resolve_export_hardware(
    root: Path, state: JsonObject, options: CampaignOptions
) -> ExportHardware:
    """Resolve optional catalog hardware-device/v1 and verified probe selection JSON paths."""
    gpu_pci_ids = discover_gpu_pci_ids(options.sys_root, gpu_device_path=options.gpu_device_path)
    device_match = discover_hardware_device_spec(
        root, explicit_path=options.hardware_device, gpu_pci_ids=gpu_pci_ids
    )
    device_path = device_match[0] if device_match is not None else None
    limits_path: Path | None = None
    if device_path is not None:
        raw_sel = state.get("probe_selection_path")
        if isinstance(raw_sel, str) and raw_sel:
            candidate = Path(raw_sel)
            if candidate.is_file() and not candidate.is_symlink():
                loaded = load_device_limits(root, candidate)
                if any(limits.rungs for limits in loaded.values()):
                    limits_path = candidate.resolve(strict=True)
    return ExportHardware(device_path=device_path, limits_path=limits_path)


def _find_torch_version_value(node: JsonValue) -> str | None:
    if isinstance(node, dict):
        raw = node.get("torch_version")
        if isinstance(raw, str):
            matched = _PUBLIC_VERSION_PREFIX.match(raw.strip())
            if matched is not None:
                return matched.group(1)
        for value in node.values():
            found = _find_torch_version_value(value)
            if found is not None:
                return found
    elif isinstance(node, list):
        for item in node:
            found = _find_torch_version_value(item)
            if found is not None:
                return found
    return None


def extract_torch_version(bundle: Path) -> str:
    """Extract public semver torch_version from bundle JSON, dropping local suffixes."""
    for path in sorted(bundle.rglob("*.json")):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            doc = load_json(path, "bundle json")
        except BenchmarkError:
            continue
        found = _find_torch_version_value(doc)
        if found is not None:
            return found
    raise BenchmarkError("BENCH_PUBLIC_RESULT", f"PyTorch bundle lacks torch_version: {bundle}")


def structured_no_bundle_reason(entry: JsonObject | None) -> str:
    """Map an unrun or no-bundle point entry to a closed public did-not-run reason code."""
    if entry is None:
        return "no_run"
    if entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE:
        return NOT_ATTEMPTED_AT_THIS_SIZE_REASON
    raw_code = entry.get("error_code")
    if isinstance(raw_code, str) and raw_code:
        if raw_code in _OOM_ERROR_CODES:
            return "out_of_memory"
        if raw_code in _UNSUPPORTED_ERROR_CODES or raw_code.startswith("BENCH_CAPABILITY_"):
            return "unsupported"
        if raw_code in _TIMEOUT_ERROR_CODES:
            return "timeout"
    return "measurement_unavailable"


def authoritative_stage_entry(stage_id: str, record: JsonObject | None) -> JsonObject | None:
    """Return the authoritative attempt or Clause 4b skip entry for one campaign stage point."""
    if record is None:
        return None
    if stage_id == STAGE_TRAIN_B16K:
        return authoritative_training_entry(record)
    attempt_2 = record.get("attempt_2")
    if isinstance(attempt_2, dict):
        return attempt_2
    attempt_1 = record.get("attempt_1")
    return attempt_1 if isinstance(attempt_1, dict) else None


def resolve_point_bundle(
    root: Path, resolved_store: Path, route_id: str, stage_id: str, entry: JsonObject | None
) -> Path | None:
    """Resolve and validate the immutable result bundle path for one campaign point."""
    if entry is None:
        return None
    raw_bundle = entry.get("result_bundle")
    status = str(entry.get("status", ""))
    if raw_bundle is None:
        if status in _COMPLETED_BUNDLE_STATUSES:
            raise BenchmarkError(
                "BENCH_PUBLIC_RESULT",
                f"completed point {stage_id}:{route_id} lacks its immutable result bundle",
            )
        return None
    if not isinstance(raw_bundle, str) or not raw_bundle.strip():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            f"invalid result_bundle value for {stage_id}:{route_id}: {raw_bundle!r}",
        )
    bundle_dir = resolve_bundle_dir(root, resolved_store, raw_bundle)
    if bundle_dir is None or bundle_dir.is_symlink():
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT",
            f"named result bundle is missing for {stage_id}:{route_id}: {raw_bundle}",
        )
    return bundle_dir


def build_point_run_context(
    operation: str,
    profile_id: str,
    public_route: PublicResultRoute,
    bundle_dir: Path | None,
    state_and_opts: tuple[JsonObject, CampaignOptions],
) -> JsonObject:
    """Build closed public run_context with source binding, runtime handling, and known defects."""
    state, options = state_and_opts
    is_pytorch = public_route.engine_id in PYTORCH_ENGINE_IDS
    runtime_version = (
        extract_torch_version(bundle_dir) if is_pytorch and bundle_dir is not None else None
    )
    runtime_mode = "eager" if is_pytorch and bundle_dir is not None else None
    return build_run_context(
        operation,
        profile_id,
        public_route,
        RunContextInput(
            source_revision=require_string(state["source_commit"], "source_commit"),
            source_tree=require_string(state["source_tree"], "source_tree"),
            machine_class=options.machine_class,
            power_mode=options.power_mode,
            runtime_version=runtime_version,
            runtime_mode=runtime_mode,
            runtime_not_applicable=not is_pytorch,
            known_defects_reviewed=options.known_defects_reviewed,
            known_defect_ids=options.known_defects,
            command_executed=bundle_dir is not None,
        ),
    )


def export_hardware_probe_evidence(
    root: Path, output_dir: Path, hw: ExportHardware, results_commit: str | None
) -> Path | None:
    """Write idempotent kamerton.hardware-probe-evidence/v1 when all binding inputs exist."""
    if hw.limits_path is None or hw.device_path is None or results_commit is None:
        return None
    if SHA1_COMMIT_PATTERN.fullmatch(results_commit) is None:
        raise BenchmarkError(
            "BENCH_ARGUMENTS",
            "--results-commit must be a 40-character lowercase hex Git SHA-1 commit",
        )
    device = load_theoretical_device(root, hw.device_path)
    loaded = load_device_limits(root, hw.limits_path)
    targets: JsonObject = {
        target: {
            "cache_bytes": loaded[target].cache_bytes,
            "probe_report_sha256s": (
                [*sorted({rung.report_sha256 for rung in loaded[target].rungs})]
                if loaded[target].cache_bytes is not None
                else []
            ),
        }
        for target in sorted(loaded)
    }
    document: JsonObject = {
        "schema": HARDWARE_PROBE_EVIDENCE_SCHEMA,
        "results_commit": results_commit,
        "device_id": device.device_id,
        "targets": targets,
    }
    payload = canonical_json_bytes(document)
    dest = output_dir / HARDWARE_PROBE_EVIDENCE_FILENAME
    if dest.is_symlink():
        raise BenchmarkError("BENCH_EXPORT_LOCATION", f"probe evidence path is symlink: {dest}")
    if dest.is_file():
        if read_regular_file(dest, maximum_bytes=MAXIMUM_JSON_BYTES + 1) == payload:
            return dest
        raise BenchmarkError(
            "BENCH_PUBLIC_RESULT", f"conflicting hardware probe evidence exists at {dest}"
        )
    parent = open_authenticated_directory(dest.parent)
    try:
        publish_file_once_at(parent, dest.name, payload, description="hardware probe evidence")
    finally:
        os.close(parent)
    return dest


__all__ = [
    "HARDWARE_PROBE_EVIDENCE_FILENAME",
    "HARDWARE_PROBE_EVIDENCE_SCHEMA",
    "ExportHardware",
    "authoritative_stage_entry",
    "build_point_run_context",
    "ensure_safe_export_dir",
    "export_hardware_probe_evidence",
    "extract_torch_version",
    "resolve_export_hardware",
    "resolve_point_bundle",
    "structured_no_bundle_reason",
]
