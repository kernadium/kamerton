"""Cached training-plan preparation, Clause 4b resolution, and per-route tuning env."""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    read_regular_file,
    require_array,
    require_object,
    require_string,
    sha256_bytes,
)
from ..learning.route_cells import PlanPreparationOptions
from ..learning.route_discovery import resolve_gpu_device_path
from ..storage.store import FileStore
from ..training_timing import ADMITTED, plan_identity
from ..training_timing.forward_skip import resolve_forward_pass_condition
from ..training_timing.plan_writer import TrainingPlanOptions
from ..training_timing.route_stops import load_training_plans_index
from ..training_timing.runner_support import forward_skipped_entry, training_retry_trigger
from .selection import CampaignRoute
from .state import StageRuntime, save_campaign_state

TRAIN_POINT_ID = "network_2_batch16384_adamw32"
TRAINING_SUMMARY_FILENAME = "training-summary.json"
FATAL_TRAINING_PREP_CODES = frozenset(
    {
        "BENCH_DESCENDANT_CLEANUP",
        "BENCH_RUNNER_ACTIVE",
        "BENCH_CAMPAIGN_STATE",
        "BENCH_PLAN_DRIFT",
        "BENCH_MEASUREMENT_LOCK",
        "BENCH_EXPORT_LOCATION",
        "BENCH_ARGUMENTS",
    }
)
_ERROR_CODE_PREFIX = re.compile(r"^([A-Z][A-Z0-9_]+):")

type TrainingPlanPrepFn = Callable[[Path, FileStore, TrainingPlanOptions], JsonObject]
type TrainingAttemptExecutor = Callable[[CampaignRoute, Path, int], JsonObject]


@dataclass(frozen=True, slots=True)
class TrainingStageConfig:
    """Execution configuration for the training benchmark stage."""

    lock_path: Path
    tuning_store: Path
    forward_b16k_summary: Path | None = None
    gpu_device_path: Path | None = None
    sysfs_drm_root: Path = Path("/sys/class/drm")


@dataclass(frozen=True, slots=True)
class TrainingStageHooks:
    """Optional injectable hooks for deterministic offline tests."""

    prepare_plans: TrainingPlanPrepFn | None = None
    execute_plan: TrainingAttemptExecutor | None = None


@dataclass(frozen=True, slots=True)
class TrainingStageResult:
    """Outcome summary of one training stage pass."""

    summary_path: Path | None
    executed_attempts: int
    skipped_finished: tuple[str, ...]
    stopped_by_operator: bool = False


@dataclass(frozen=True, slots=True)
class ResolvedTrainingInput:
    """Prepared plan and Clause 4b resolution for one route in the training stage."""

    index_sha: str
    plan_path: Path | None
    plan_sha: str | None
    skip_entry: JsonObject | None
    forward_comparison: JsonObject | None


def training_tuning_env(route: CampaignRoute, tuning_store: Path) -> tuple[Path | None, str | None]:
    """Return (KAMERTON_TUNING_STORE, KAMERTON_TUNING_PHASE) for one training route."""
    store_path = tuning_store if route.tuning_roots else None
    phase = "replay" if route.reads_tuning_phase else None
    return store_path, phase


def _plan_output_directory(
    root: Path, resolved_store: Path, route_id: str, attempt_number: int
) -> Path:
    leaf = route_id if attempt_number == 1 else f"{route_id}-attempt-{attempt_number}"
    if resolved_store.is_relative_to(root):
        base = resolved_store / "training-plans"
    else:
        digest = sha256_bytes(str(resolved_store).encode("utf-8"))[:16]
        base = root / "build/benchmark/campaign-training-plans" / digest
    candidate = base / leaf
    if candidate.exists():
        return base / f"{leaf}-{secrets.token_hex(4)}"
    return candidate


def _cache_route_training_plan(
    runtime: StageRuntime,
    route_id: str,
    index_ref: tuple[Path, str],
    attempt_number: int,
) -> None:
    index_path, index_sha = index_ref
    plans_map = require_object(runtime.handle.state["training_plans"], "campaign training_plans")
    plans_map[route_id] = {
        "index_path": str(index_path),
        "sha256": index_sha,
        "attempt_number": attempt_number,
    }
    save_campaign_state(runtime.handle.path, runtime.handle.state)


def _load_verified_cached_index(plans_map: JsonObject, route_id: str) -> tuple[Path, str]:
    cached = require_object(plans_map[route_id], f"training plan {route_id}")
    index_path = Path(require_string(cached.get("index_path"), "training plan index_path"))
    expected_sha = require_string(cached.get("sha256"), "training plan sha256")
    if index_path.is_symlink() or not index_path.is_file():
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            f"cached training plan index is missing: {index_path}",
        )
    if sha256_bytes(read_regular_file(index_path)) != expected_sha:
        raise BenchmarkError(
            "BENCH_CAMPAIGN_STATE",
            f"cached training plan index digest differs: {index_path}",
        )
    return index_path, expected_sha


def resolve_cached_route_plan_ref(
    runtime: StageRuntime, route_id: str
) -> tuple[str, str | None] | None:
    """Return verified (index_sha256, admitted_plan_sha256) from cached training_plans."""
    plans_map = require_object(runtime.handle.state["training_plans"], "campaign training_plans")
    if route_id not in plans_map:
        return None
    index_path, index_sha = _load_verified_cached_index(plans_map, route_id)
    point, _missing = _extract_target_point(index_path, route_id)
    if point is not None and point.get("status") == ADMITTED:
        _plan_path, plan_sha = _resolve_plan_file(runtime.root, point)
        return index_sha, plan_sha
    return index_sha, None


def ensure_route_training_plan(
    runtime: StageRuntime,
    route: CampaignRoute,
    config: TrainingStageConfig,
    prepare_fn: TrainingPlanPrepFn,
    *,
    attempt_number: int = 1,
) -> tuple[Path, str, bool]:
    """Prepare or validate cached training-plans index; returns (path, sha256, from_cache)."""
    plans_map = require_object(runtime.handle.state["training_plans"], "campaign training_plans")
    if route.route_id in plans_map:
        index_path, expected_sha = _load_verified_cached_index(plans_map, route.route_id)
        return index_path, expected_sha, True

    resolved_store = runtime.store.root.resolve(strict=True)
    gpu_path: Path | None = None
    if route.target == "gpu":
        resolved_gpu = resolve_gpu_device_path(
            route.descriptor.requested_execution,
            route=route.route_row,
            explicit_gpu_path=config.gpu_device_path,
            sysfs_drm_root=config.sysfs_drm_root,
        )
        gpu_path = None if resolved_gpu is None else Path(resolved_gpu)
    out_dir = _plan_output_directory(runtime.root, resolved_store, route.route_id, attempt_number)
    prepared = prepare_fn(
        runtime.root,
        runtime.store,
        TrainingPlanOptions(
            output_directory=out_dir,
            binding=PlanPreparationOptions(
                route_selector=route.route_id,
                lock_path=config.lock_path,
                gpu_device_path=gpu_path,
                observe_runtime=True,
            ),
        ),
    )
    rel_index = require_string(prepared["path"], "training index path")
    index_path = Path(rel_index) if Path(rel_index).is_absolute() else (runtime.root / rel_index)
    index_sha = require_string(prepared["sha256"], "training index sha256")
    return index_path, index_sha, False


def _extract_target_point(index_path: Path, route_id: str) -> tuple[JsonObject | None, str | None]:
    _index, _profiles, planned = load_training_plans_index(index_path)
    if route_id not in planned:
        return None, f"route {route_id} absent from training plans index"
    for raw_point in require_array(planned[route_id]["points"], "training points"):
        point = require_object(raw_point, "training point")
        if point.get("point_id") == TRAIN_POINT_ID:
            return point, None
    return None, f"training point {TRAIN_POINT_ID} absent for {route_id}"


def _resolve_plan_file(root: Path, point: JsonObject) -> tuple[Path, str]:
    plan_ref = require_object(point["plan"], "indexed plan")
    rel_path = require_string(plan_ref["path"], "indexed plan path")
    expected_sha = require_string(plan_ref["sha256"], "indexed plan sha256")
    plan_path = Path(rel_path) if Path(rel_path).is_absolute() else (root / rel_path)
    if plan_path.is_symlink() or not plan_path.is_file():
        raise BenchmarkError("BENCH_TRAINING_PLANS", f"training plan file missing: {plan_path}")
    if sha256_bytes(read_regular_file(plan_path)) != expected_sha:
        raise BenchmarkError("BENCH_TRAINING_PLANS", f"training plan digest mismatch: {plan_path}")
    return plan_path, expected_sha


def _extract_not_admitted_error_code(point: JsonObject | None, reason: str) -> str:
    raw_code = point.get("error_code") if point is not None else None
    if isinstance(raw_code, str) and raw_code:
        return raw_code
    match = _ERROR_CODE_PREFIX.match(reason)
    if match is not None:
        return match.group(1)
    return "BENCH_TRAINING_PLANS"


def _build_not_admitted_entry(
    point: JsonObject | None, missing_reason: str | None, plan_id: str
) -> JsonObject:
    reason = missing_reason or str(point.get("reason") if point is not None else "not_admitted")
    error_code = _extract_not_admitted_error_code(point, reason)
    if error_code == "BENCH_CANCELLED":
        raise BenchmarkError("BENCH_CANCELLED", reason)
    if error_code in FATAL_TRAINING_PREP_CODES:
        raise BenchmarkError(error_code, reason)
    raw_exit = point.get("exit_status") if point is not None else None
    return {
        "point_id": TRAIN_POINT_ID,
        "plan_id": plan_id,
        "status": "failed",
        "outcome": None,
        "reason": reason,
        "result_bundle": None,
        "error_code": error_code,
        "wall_duration_ns": 1,
        **({"exit_status": raw_exit} if type(raw_exit) is int else {}),
        **(
            {"has_valid_failed_report": True}
            if point is not None and point.get("has_valid_failed_report") is True
            else {}
        ),
    }


def resolve_route_training_input(
    runtime: StageRuntime,
    route: CampaignRoute,
    config: TrainingStageConfig,
    prepare_fn: TrainingPlanPrepFn,
    *,
    attempt_number: int = 1,
) -> ResolvedTrainingInput:
    """Resolve the training plan (caching non-retryable outcomes) and evaluate Clause 4b."""
    index_path, index_sha, from_cache = ensure_route_training_plan(
        runtime, route, config, prepare_fn, attempt_number=attempt_number
    )
    point, missing_reason = _extract_target_point(index_path, route.route_id)
    plan_id = plan_identity(route.route_id, TRAIN_POINT_ID)
    if point is None or point.get("status") != ADMITTED:
        if (
            point is not None
            and point.get("status") == "not_attempted_at_this_size"
            and isinstance(point.get("forward_evidence"), dict)
        ):
            if not from_cache:
                _cache_route_training_plan(
                    runtime, route.route_id, (index_path, index_sha), attempt_number
                )
            skip_entry = forward_skipped_entry(
                TRAIN_POINT_ID,
                plan_id,
                require_object(point["forward_evidence"], "forward_evidence"),
            )
            return ResolvedTrainingInput(index_sha, None, None, skip_entry, None)
        not_admitted = _build_not_admitted_entry(point, missing_reason, plan_id)
        if not from_cache and runtime.stopped():
            raise BenchmarkError("BENCH_CANCELLED", str(not_admitted["reason"]))
        retry_trigger = (
            training_retry_trigger(runtime.store, not_admitted) if attempt_number == 1 else None
        )
        if retry_trigger is None and not from_cache:
            _cache_route_training_plan(
                runtime, route.route_id, (index_path, index_sha), attempt_number
            )
        return ResolvedTrainingInput(index_sha, None, None, not_admitted, None)
    plan_path, plan_sha = _resolve_plan_file(runtime.root, point)
    if not from_cache:
        _cache_route_training_plan(runtime, route.route_id, (index_path, index_sha), attempt_number)
    condition = point.get("forward_pass_condition")
    summaries = (
        (config.forward_b16k_summary,)
        if config.forward_b16k_summary is not None and config.forward_b16k_summary.is_file()
        else ()
    )
    if condition is not None:
        resolution = resolve_forward_pass_condition(runtime.root, condition, summaries)
        if resolution.decision == "skip_training" and resolution.forward_evidence is not None:
            skip_entry = forward_skipped_entry(TRAIN_POINT_ID, plan_id, resolution.forward_evidence)
            return ResolvedTrainingInput(index_sha, plan_path, plan_sha, skip_entry, None)
        return ResolvedTrainingInput(
            index_sha, plan_path, plan_sha, None, resolution.forward_comparison
        )
    return ResolvedTrainingInput(index_sha, plan_path, plan_sha, None, None)


__all__ = [
    "FATAL_TRAINING_PREP_CODES",
    "TRAINING_SUMMARY_FILENAME",
    "TRAIN_POINT_ID",
    "ResolvedTrainingInput",
    "TrainingAttemptExecutor",
    "TrainingPlanPrepFn",
    "TrainingStageConfig",
    "TrainingStageHooks",
    "TrainingStageResult",
    "ensure_route_training_plan",
    "resolve_cached_route_plan_ref",
    "resolve_route_training_input",
    "training_tuning_env",
]
