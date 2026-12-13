"""Durable, source- and plan-bound probe state, verification, and selection output."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    read_regular_file,
    require_object,
    require_string,
    sha256_bytes,
)
from ..runtime.git_runner import HEX_OBJECT_ID_PATTERN, checkout_head_commit
from ..storage.store import FileStore
from .errors import ConfigurationError
from .receipts import load_acquired_rung
from .task_limits import SELECTION_SCHEMA
from .work_model.ladder import MeasuredRung
from .work_model.model_types import FloatFormat, MatrixFormat

CAMPAIGN_PROBES_STATE_SCHEMA = "kamerton.campaign-hardware-probes-state/v1"
GPU_MEMORY_PROBE_STATE_SCHEMA = "kamerton.campaign-gpu-memory-probe/v1"
PROBES_STATE_FILENAME = "probes-state.json"
GPU_MEMORY_PROBE_FILENAME = "gpu-memory-probe.json"
SELECTION_FILENAME = "selection.json"
TIMING_MARKER_FILENAME = "no-other-timing-window"

type VerifyRungFn = Callable[[Literal["cpu", "gpu"], Path, Path, Path], object]


@dataclass(frozen=True, slots=True)
class RungExpectation:
    """Expected physical producer, shape, format, and buffer extent for one probe rung."""

    rung_id: str
    device: Literal["CPU", "GPU"]
    target: Literal["cpu", "gpu"]
    matrix_shape: tuple[int, int, int]
    operand_format: FloatFormat
    output_format: FloatFormat
    buffer_bytes: int
    gpu_pci_bus_id: str | None = None


def require_git_head_commit(root: Path) -> str:
    """Return the verified Git HEAD commit SHA, refusing unknown/non-Git checkouts."""
    commit = checkout_head_commit(root)
    if commit is None or HEX_OBJECT_ID_PATTERN.fullmatch(commit) is None:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "campaign hardware probes require a verifiable Git checkout HEAD commit",
        )
    return commit


def _fsync_parent(directory: Path) -> None:
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def atomic_write_canonical_json(path: Path, document: JsonObject, *, mode: int = 0o644) -> str:
    """Atomically write canonical JSON via exclusive temp file + fsync + replace; return SHA-256."""
    if path.is_symlink():
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json_bytes(document)
    temp_path = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    descriptor = os.open(temp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode)
    try:
        try:
            handle = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        temp_path.replace(path)
        _fsync_parent(path.parent)
    except BaseException:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return sha256_bytes(payload)


def write_receipt_once(receipt_path: Path, receipt: JsonObject) -> str:
    """Create one probe receipt JSON file once via FileStore without following symlinks."""
    if receipt_path.is_symlink() or receipt_path.exists():
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", f"probe receipt already exists: {receipt_path}"
        )
    parent = receipt_path.absolute().parent
    if parent.resolve(strict=True) != parent:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "probe receipt parent must be symlink-free")
    store = FileStore(parent)
    try:
        store.create_once_json(store.root / receipt_path.name, receipt)
    finally:
        store.close()
    return sha256_bytes(read_regular_file(receipt_path))


def _reject_symlinks_on_path(candidate: Path) -> None:
    current = candidate
    while not current.exists() and current != current.parent:
        if current.is_symlink():
            raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"symlink disallowed in path: {current}")
        current = current.parent
    if current.is_symlink():
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"symlink disallowed in path: {current}")


def resolve_probe_workspace(root: Path, state_root: Path) -> tuple[Path, Path]:
    """Return canonical (workspace, state_root), confining artifacts under repository root."""
    canonical_root = root.resolve(strict=True)
    absolute_state = state_root if state_root.is_absolute() else (canonical_root / state_root)
    _reject_symlinks_on_path(absolute_state)
    absolute_state.mkdir(parents=True, exist_ok=True)
    canonical_state = absolute_state.resolve(strict=True)
    if canonical_state.is_relative_to(canonical_root):
        workspace = canonical_state / "hardware-limits"
    else:
        digest = sha256_bytes(str(canonical_state).encode("utf-8"))[:16]
        workspace = canonical_root / "build/hardware-limits/campaigns" / digest
    _reject_symlinks_on_path(workspace)
    for subdir in ("evidence", "reports", "receipts"):
        folder = workspace / subdir
        _reject_symlinks_on_path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if folder.resolve(strict=True) != folder:
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT", f"probe workspace contains symlink: {folder}"
            )
    resolved_workspace = workspace.resolve(strict=True)
    if resolved_workspace != workspace or not resolved_workspace.is_relative_to(canonical_root):
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "probe workspace must resolve canonically inside repository root",
        )
    return resolved_workspace, canonical_state


def load_or_init_probe_state(
    state_path: Path,
    *,
    source_commit: str,
    probe_workspace: Path,
    canonical_state_root: Path,
) -> JsonObject:
    """Load and bind existing probes-state.json to source_commit, or initialize fresh state."""
    if HEX_OBJECT_ID_PATTERN.fullmatch(source_commit) is None:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "probe state requires a valid Git commit SHA")
    if not state_path.exists():
        return {
            "schema": CAMPAIGN_PROBES_STATE_SCHEMA,
            "source_commit": source_commit,
            "state_root": str(canonical_state_root),
            "probe_workspace": str(probe_workspace),
            "device_plans": {},
            "devices": {},
            "rungs": {},
        }
    loaded = load_json(state_path, "campaign probe state", canonical=True)
    if loaded.get("schema") != CAMPAIGN_PROBES_STATE_SCHEMA:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "unsupported campaign probe state schema")
    if loaded.get("source_commit") != source_commit:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            "campaign probe state source_commit differs from current checkout HEAD",
        )
    require_object(loaded.get("devices"), "campaign probe state devices")
    require_object(loaded.get("rungs"), "campaign probe state rungs")
    if "device_plans" not in loaded:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", "campaign probe state lacks device_plans binding"
        )
    require_object(loaded.get("device_plans"), "campaign probe state device_plans")
    return loaded


def reconcile_device_plans(
    state: JsonObject,
    requested_plans: Mapping[str, JsonObject],
    *,
    requested_unavailable: Mapping[str, str] | None = None,
) -> None:
    """Verify existing per-device plans match; refuse failed discovery on cached devices."""
    recorded = require_object(state["device_plans"], "campaign probe state device_plans")
    rungs = require_object(state["rungs"], "campaign probe state rungs")
    for device_key, reason in (requested_unavailable or {}).items():
        has_saved_rungs = any(
            isinstance(rec, dict) and rec.get("device") == device_key for rec in rungs.values()
        )
        if device_key in recorded or has_saved_rungs:
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT",
                f"cannot verify recorded {device_key} probes because discovery failed ({reason}); "
                f"refusing to reuse unverified cached {device_key} results",
            )
    for device_key, plan in requested_plans.items():
        if device_key in recorded:
            existing = require_object(recorded[device_key], f"{device_key} probe plan")
            if existing != plan:
                raise BenchmarkError(
                    "BENCH_HARDWARE_LIMIT",
                    f"{device_key} probe plan differs from recorded campaign state; "
                    "refusing to reuse probes from a different machine or reference configuration",
                )
        else:
            recorded[device_key] = plan


def _check_measured_rung_matches(rung: MeasuredRung, expectation: RungExpectation) -> None:
    expected_provider = "openblas" if expectation.target == "cpu" else "rocblas"
    expected_format = MatrixFormat(expectation.operand_format, "fp32", expectation.output_format)
    expected_working_set = 2 * expectation.buffer_bytes
    if rung.provider != expected_provider:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"probe rung {expectation.rung_id} provider {rung.provider!r} "
            f"differs from expected {expected_provider!r}",
        )
    if rung.matrix_shape != expectation.matrix_shape:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"probe rung {expectation.rung_id} matrix shape {rung.matrix_shape} "
            f"differs from expected {expectation.matrix_shape}",
        )
    if rung.matrix_format != expected_format:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"probe rung {expectation.rung_id} format {rung.matrix_format} "
            f"differs from expected {expected_format}",
        )
    if rung.memory_working_set_bytes != expected_working_set:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"probe rung {expectation.rung_id} memory working set {rung.memory_working_set_bytes} "
            f"differs from expected {expected_working_set}",
        )
    if (
        expectation.target == "gpu"
        and expectation.gpu_pci_bus_id is not None
        and rung.gpu_pci_bus_id != expectation.gpu_pci_bus_id.casefold()
    ):
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT",
            f"probe rung {expectation.rung_id} GPU PCI bus ID {rung.gpu_pci_bus_id!r} "
            f"differs from expected {expectation.gpu_pci_bus_id!r}",
        )


def verify_rung_evidence(
    root: Path,
    expectation: RungExpectation,
    report_path: Path,
    receipt_path: Path,
    *,
    verify_fn: VerifyRungFn = load_acquired_rung,
) -> object:
    """Verify report + receipt authenticity and match actual rung dimensions/formats/producer."""
    try:
        verified = verify_fn(expectation.target, report_path, receipt_path, root)
    except (BenchmarkError, ConfigurationError, OSError, ValueError) as error:
        raise BenchmarkError(
            "BENCH_HARDWARE_LIMIT", f"probe verification failed for {report_path}: {error}"
        ) from error
    if isinstance(verified, MeasuredRung):
        _check_measured_rung_matches(verified, expectation)
    return verified


def verify_cached_rung(
    root: Path,
    rung_record: JsonObject,
    *,
    expectation: RungExpectation | None = None,
    verify_fn: VerifyRungFn = load_acquired_rung,
) -> tuple[Path, Path]:
    """Verify a previously succeeded rung's report/receipt digests and acquired-rung validity."""
    raw_target = require_string(rung_record.get("target"), "rung target")
    if raw_target not in {"cpu", "gpu"}:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", f"invalid cached rung target: {raw_target!r}")
    target = cast(Literal["cpu", "gpu"], raw_target)
    report_path = Path(require_string(rung_record.get("report_path"), "cached report_path"))
    receipt_path = Path(require_string(rung_record.get("receipt_path"), "cached receipt_path"))
    expected_report_sha = require_string(rung_record.get("report_sha256"), "cached report_sha256")
    expected_receipt_sha = require_string(
        rung_record.get("receipt_sha256"), "cached receipt_sha256"
    )
    for label, path, expected_sha in (
        ("report", report_path, expected_report_sha),
        ("receipt", receipt_path, expected_receipt_sha),
    ):
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT", f"cached probe {label} is missing or non-regular: {path}"
            )
        actual_sha = sha256_bytes(read_regular_file(path))
        if actual_sha != expected_sha:
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT",
                f"cached probe {label} digest differs from recorded state: {path}",
            )
    if expectation is not None:
        verify_rung_evidence(root, expectation, report_path, receipt_path, verify_fn=verify_fn)
    else:
        try:
            verify_fn(target, report_path, receipt_path, root)
        except (BenchmarkError, ConfigurationError, OSError, ValueError) as error:
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT",
                f"cached probe verification failed for {report_path}: {error}",
            ) from error
    return report_path, receipt_path


def verify_all_cached_succeeded_rungs(
    root: Path,
    state: JsonObject,
    *,
    expectations: Mapping[str, RungExpectation],
    verify_fn: VerifyRungFn = load_acquired_rung,
) -> list[str]:
    """Verify every previously succeeded rung against its bound expectation; fail closed."""
    rungs = require_object(state.get("rungs"), "campaign probe state rungs")
    verified_ids: list[str] = []
    for rung_id in sorted(rungs):
        record = require_object(rungs[rung_id], f"rung {rung_id}")
        if record.get("status") == "succeeded":
            exp = expectations.get(rung_id)
            if exp is None:
                raise BenchmarkError(
                    "BENCH_HARDWARE_LIMIT",
                    f"cached probe rung {rung_id} is not covered by any recorded device plan",
                )
            verify_cached_rung(root, record, expectation=exp, verify_fn=verify_fn)
            verified_ids.append(rung_id)
    return verified_ids


def fresh_attempt_paths(workspace: Path, rung_id: str, attempt_number: int) -> tuple[Path, Path]:
    """Allocate unused canonical report and receipt paths for one probe attempt."""
    suffix = attempt_number
    while True:
        report_path = workspace / "reports" / f"probe-{rung_id}-attempt-{suffix}.json"
        receipt_path = workspace / "receipts" / f"probe-{rung_id}-attempt-{suffix}.json"
        if not report_path.exists() and not receipt_path.exists():
            return report_path, receipt_path
        suffix += 1


def write_campaign_selection(workspace: Path, state: JsonObject) -> Path | None:
    """Write selection.json from verified succeeded rungs, or return None when none succeeded."""
    rungs = require_object(state.get("rungs"), "campaign probe state rungs")
    devices: dict[str, list[JsonValue]] = {}
    for rung_id in sorted(rungs):
        record = require_object(rungs[rung_id], f"rung {rung_id}")
        if record.get("status") != "succeeded":
            continue
        device = require_string(record.get("device"), f"rung {rung_id} device")
        report_path = require_string(record.get("report_path"), f"rung {rung_id} report_path")
        receipt_path = require_string(record.get("receipt_path"), f"rung {rung_id} receipt_path")
        devices.setdefault(device, []).append(
            {"report_path": report_path, "receipt_path": receipt_path}
        )
    selection_path = workspace / SELECTION_FILENAME
    if not devices:
        if selection_path.exists() and not selection_path.is_symlink():
            selection_path.unlink()
        return None
    ordered_devices: JsonObject = {key: devices[key] for key in ("CPU", "GPU") if key in devices}
    atomic_write_canonical_json(
        selection_path,
        {"schema": SELECTION_SCHEMA, "devices": ordered_devices},
    )
    return selection_path


__all__ = [
    "CAMPAIGN_PROBES_STATE_SCHEMA",
    "GPU_MEMORY_PROBE_FILENAME",
    "GPU_MEMORY_PROBE_STATE_SCHEMA",
    "PROBES_STATE_FILENAME",
    "SELECTION_FILENAME",
    "TIMING_MARKER_FILENAME",
    "RungExpectation",
    "VerifyRungFn",
    "atomic_write_canonical_json",
    "fresh_attempt_paths",
    "load_or_init_probe_state",
    "reconcile_device_plans",
    "require_git_head_commit",
    "resolve_probe_workspace",
    "verify_all_cached_succeeded_rungs",
    "verify_cached_rung",
    "verify_rung_evidence",
    "write_campaign_selection",
    "write_receipt_once",
]
