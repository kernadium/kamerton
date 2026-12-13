"""Durable fixed-path receipts for untimed workload-specific training tuning fills."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..hardware_limits.campaign_probe_state import atomic_write_canonical_json
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_string,
    sha256_bytes,
)
from ..publication.same_computation import NO_TUNING_CHOICES, STORE_VARIABLE, tuning_choices
from ..route_runner import tuning
from ..route_runner.tuning import WorkloadFillScope, training_workload_key
from ..storage.store import FileStore
from .selection import CampaignRoute
from .state import StageRuntime
from .training_plans import TRAIN_POINT_ID

TRAINING_FILL_RECEIPT_SCHEMA = "kamerton.training-tuning-fill-receipt/v1"
TRAINING_FILL_RECEIPT_FILENAME = "training-fill-receipt.json"
TRAINING_FILLS_DIRECTORY = Path("training-tuning-fills")
_RECEIPT_FILE_MODE = 0o600


@dataclass(frozen=True, slots=True)
class FillReceiptTarget:
    """Route, tuning store, and workload key identifying one fixed-path training fill receipt."""

    route: CampaignRoute
    tuning_store: Path
    workload_key: str


@dataclass(frozen=True, slots=True)
class FillReceiptOutcome:
    """Lifecycle status and post-fill digest recorded in a training fill receipt."""

    status: str
    fill_status: str
    after_sha: str | None
    tuning_fill_record: str | None


@dataclass(frozen=True, slots=True)
class FillReceiptState:
    """Initial pre-fill baseline and attempt list carried from the fixed-path receipt."""

    initial_before_sha: str | None
    initial_before_populated: bool
    attempt_numbers: list[int]


def tuning_choices_sha256(tuning_roots: tuple[str, ...], tuning_store: Path) -> str | None:
    """Return the canonical digest of declared tuning roots, or None when absent."""
    if not tuning_roots or not tuning_store.exists():
        return None
    manifest = tuning_choices(tuning_roots, {STORE_VARIABLE: str(tuning_store)})
    if manifest == NO_TUNING_CHOICES:
        return None
    return sha256_bytes(canonical_json_bytes(manifest))


def training_fill_receipt_location(
    store: FileStore, route_id: str, tuning_store: Path, workload_key: str
) -> tuple[Path, Path]:
    """Return the fixed (relative_dir, resolved_receipt_path) for one campaign/route/workload."""
    scope_digest = sha256_bytes(
        canonical_json_bytes(
            {
                "route_id": route_id,
                "tuning_store": str(tuning_store),
                "workload_key": workload_key,
            }
        )
    )
    rel_dir = TRAINING_FILLS_DIRECTORY / f"{route_id}-{scope_digest[:16]}"
    return rel_dir, store.root.resolve(strict=True) / rel_dir / TRAINING_FILL_RECEIPT_FILENAME


def attach_training_fill_receipt(entry: JsonObject, receipt_rel: str | None) -> JsonObject:
    """Attach the store-relative training-fill receipt link to a training entry when present."""
    if receipt_rel is not None:
        entry["training_fill_receipt"] = receipt_rel
    return entry


def relative_receipt_path(store: FileStore, receipt_path: Path | None) -> str | None:
    """Format a receipt path inside the campaign store as a store-relative POSIX path."""
    if receipt_path is None:
        return None
    return receipt_path.relative_to(store.root.resolve(strict=True)).as_posix()


def existing_training_fill_receipt(
    root: Path,
    store: FileStore,
    route: CampaignRoute,
    plan_path: Path,
    tuning_store: Path,
) -> Path | None:
    """Return the fixed training-fill receipt path for a plan when it already exists on disk."""
    if not route.tuning_roots:
        return None
    resolved_plan = plan_path if plan_path.is_absolute() else root / plan_path
    try:
        plan_document = load_json(resolved_plan, "training plan")
        workload_key = training_workload_key(plan_document)
    except BenchmarkError, OSError:
        return None
    _rel_dir, receipt_path = training_fill_receipt_location(
        store, route.route_id, tuning_store, workload_key
    )
    if receipt_path.is_symlink() or not receipt_path.is_file():
        return None
    return receipt_path


def receipt_for_adopted_job(
    root: Path,
    store: FileStore,
    route: CampaignRoute | None,
    terminal: JsonObject,
    tuning_store: Path,
) -> str | None:
    """Locate the existing store-relative receipt path for an adopted training attempt."""
    if route is None or not route.tuning_roots:
        return None
    job_id = terminal.get("job_id")
    if not isinstance(job_id, str):
        return None
    job = next((item for item in store.jobs() if item.get("job_id") == job_id), None)
    if job is None or not isinstance(job.get("plan_path"), str):
        return None
    receipt = existing_training_fill_receipt(
        root, store, route, Path(str(job["plan_path"])), tuning_store
    )
    return relative_receipt_path(store, receipt)


def build_receipt_document(
    target: FillReceiptTarget,
    state: FillReceiptState,
    outcome: FillReceiptOutcome,
) -> JsonObject:
    """Assemble one canonical training-fill receipt document."""
    route = target.route
    changed: bool | None = (
        None if outcome.after_sha is None else (state.initial_before_sha != outcome.after_sha)
    )
    return {
        "schema": TRAINING_FILL_RECEIPT_SCHEMA,
        "status": outcome.status,
        "route_id": route.route_id,
        "point_id": TRAIN_POINT_ID,
        "workload_key": target.workload_key,
        "tuning_store": str(target.tuning_store),
        "tuning_roots": list(route.tuning_roots),
        "reads_tuning_phase": route.reads_tuning_phase,
        "initial_before_tuning_choices_sha256": state.initial_before_sha,
        "initial_before_populated": state.initial_before_populated,
        "attempt_numbers": cast(list[JsonValue], list(state.attempt_numbers)),
        "fill_status": outcome.fill_status,
        "after_tuning_choices_sha256": outcome.after_sha,
        "store_digest_changed": changed,
        "tuning_fill_record": outcome.tuning_fill_record,
    }


def _parse_attempt_numbers(raw: JsonValue) -> list[int]:
    items = require_array(raw, "attempt_numbers")
    numbers: list[int] = []
    for item in items:
        if type(item) is not int or item < 1:
            raise BenchmarkError("BENCH_SAME_COMPUTATION", "invalid training fill attempt_numbers")
        numbers.append(item)
    return numbers


def load_and_validate_receipt(
    receipt_path: Path, route: CampaignRoute, tuning_store: Path, workload_key: str
) -> JsonObject:
    """Load one fixed-path receipt fail-closed and verify its route/store/workload binding."""
    if receipt_path.is_symlink() or receipt_path.parent.is_symlink():
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION", "training fill receipt path cannot be a symlink"
        )
    if not receipt_path.is_file():
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            f"missing training fill receipt for {route.route_id} at {receipt_path.name}",
        )
    receipt = load_json(receipt_path, "training fill receipt", canonical=True)
    expected: dict[str, JsonValue] = {
        "schema": TRAINING_FILL_RECEIPT_SCHEMA,
        "route_id": route.route_id,
        "point_id": TRAIN_POINT_ID,
        "workload_key": workload_key,
        "tuning_store": str(tuning_store),
        "tuning_roots": cast(list[JsonValue], list(route.tuning_roots)),
        "reads_tuning_phase": route.reads_tuning_phase,
    }
    for key, value in expected.items():
        if receipt.get(key) != value:
            raise BenchmarkError(
                "BENCH_SAME_COMPUTATION", f"training fill receipt mismatch on {key}"
            )
    if receipt.get("status") not in {"started", "completed"}:
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "invalid training fill receipt status")
    before_sha = receipt.get("initial_before_tuning_choices_sha256")
    if before_sha is not None and not isinstance(before_sha, str):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "invalid initial_before digest in receipt")
    if not isinstance(receipt.get("initial_before_populated"), bool):
        raise BenchmarkError("BENCH_SAME_COMPUTATION", "invalid initial_before_populated flag")
    _parse_attempt_numbers(receipt.get("attempt_numbers"))
    return receipt


def _resume_existing_receipt(
    receipt_path: Path,
    route: CampaignRoute,
    tuning_store: Path,
    workload_key: str,
    attempt_number: int,
) -> tuple[str | None, FillReceiptState | None]:
    receipt = load_and_validate_receipt(receipt_path, route, tuning_store, workload_key)
    scope = WorkloadFillScope(route.route_id, workload_key)
    if receipt["status"] == "completed":
        expected_after = require_string(
            receipt.get("after_tuning_choices_sha256"), "after_tuning_choices_sha256"
        )
        current_sha = tuning_choices_sha256(route.tuning_roots, tuning_store)
        if (
            tuning.tuning_store_populated(
                tuning_store, route.tuning_roots, xla=route.reads_tuning_phase, scope=scope
            )
            and current_sha == expected_after
        ):
            return expected_after, None
        raise BenchmarkError(
            "BENCH_SAME_COMPUTATION",
            "tuning store state changed after completed training fill receipt",
        )
    attempts = _parse_attempt_numbers(receipt.get("attempt_numbers"))
    if attempt_number not in attempts:
        attempts.append(attempt_number)
    before_raw = receipt.get("initial_before_tuning_choices_sha256")
    state = FillReceiptState(
        initial_before_sha=before_raw if isinstance(before_raw, str) else None,
        initial_before_populated=bool(receipt["initial_before_populated"]),
        attempt_numbers=attempts,
    )
    return None, state


def prepare_fill_receipt(
    runtime: StageRuntime,
    route: CampaignRoute,
    tuning_store: Path,
    workload_key: str,
    attempt_number: int,
) -> tuple[str | None, FillReceiptState | None, Path, Path]:
    """Create the initial fixed-path receipt once or load an existing one without overwriting."""
    rel_dir, receipt_path = training_fill_receipt_location(
        runtime.store, route.route_id, tuning_store, workload_key
    )
    if receipt_path.exists() or receipt_path.is_symlink():
        reused_sha, state = _resume_existing_receipt(
            receipt_path, route, tuning_store, workload_key, attempt_number
        )
        return reused_sha, state, rel_dir, receipt_path
    scope = WorkloadFillScope(route.route_id, workload_key)
    before_sha = tuning_choices_sha256(route.tuning_roots, tuning_store)
    runtime.store.create_directory(rel_dir)
    store_receipt = runtime.store.root / rel_dir / TRAINING_FILL_RECEIPT_FILENAME
    target = FillReceiptTarget(route, tuning_store, workload_key)
    if tuning.tuning_store_populated(
        tuning_store, route.tuning_roots, xla=route.reads_tuning_phase, scope=scope
    ):
        state = FillReceiptState(before_sha, before_sha is not None, [attempt_number])
        runtime.store.publish_once_json(
            store_receipt,
            build_receipt_document(
                target,
                state,
                FillReceiptOutcome("completed", "already_populated", before_sha, None),
            ),
        )
        return before_sha, None, rel_dir, receipt_path
    before_populated = before_sha is not None and tuning.roots_populated(
        tuning_store, route.tuning_roots, xla=route.reads_tuning_phase
    )
    state = FillReceiptState(before_sha, before_populated, [attempt_number])
    runtime.store.publish_once_json(
        store_receipt,
        build_receipt_document(
            target,
            state,
            FillReceiptOutcome("started", "started", None, None),
        ),
    )
    return None, state, rel_dir, receipt_path


def complete_fill_receipt(
    receipt_path: Path,
    target: FillReceiptTarget,
    state: FillReceiptState,
    outcome: FillReceiptOutcome,
) -> None:
    """Atomically finalize a started fill receipt while preserving its initial before-digest."""
    completed = build_receipt_document(target, state, outcome)
    atomic_write_canonical_json(receipt_path, completed, mode=_RECEIPT_FILE_MODE)


__all__ = [
    "TRAINING_FILLS_DIRECTORY",
    "TRAINING_FILL_RECEIPT_FILENAME",
    "TRAINING_FILL_RECEIPT_SCHEMA",
    "FillReceiptOutcome",
    "FillReceiptState",
    "FillReceiptTarget",
    "attach_training_fill_receipt",
    "build_receipt_document",
    "complete_fill_receipt",
    "existing_training_fill_receipt",
    "load_and_validate_receipt",
    "prepare_fill_receipt",
    "receipt_for_adopted_job",
    "relative_receipt_path",
    "training_fill_receipt_location",
    "tuning_choices_sha256",
]
