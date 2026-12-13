"""Verify and load same-run result bundles recorded in kamerton.training-route-run/v1."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from ..forward_session.reference_record import load_reference_check
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_string,
    validate_relative_path,
)
from ..preview.preview_results import Cell, attempt_start_times
from ..storage.store import FileStore
from . import plan_identity, plan_prefix

_BUNDLE_PATH_PARTS = 4
_MIN_JOB_PATH_PARTS = 2


@dataclass(frozen=True, slots=True)
class StoreJobIndex:
    """Snapshot of non-removed succeeded queue jobs and attempt start times."""

    succeeded_jobs: dict[tuple[str, str, str], JsonObject]
    started_ms: dict[str, int]
    job_order: dict[str, int]

    @classmethod
    def from_store(cls, store: FileStore) -> StoreJobIndex:
        state = store.load_queue()
        started_ms = attempt_start_times(state)
        succeeded_jobs: dict[tuple[str, str, str], JsonObject] = {}
        job_order: dict[str, int] = {}
        for index, job in enumerate(store.job_statuses(state)):
            job_id = require_string(job["job_id"], "job id")
            job_order[job_id] = index
            if job["removed"] is True or job["status"] != "succeeded":
                continue
            plan_id = require_string(job["plan_id"], "plan id")
            plan_sha256 = require_string(job["plan_sha256"], "plan sha256")
            succeeded_jobs[job_id, plan_id, plan_sha256] = job
        return cls(succeeded_jobs=succeeded_jobs, started_ms=started_ms, job_order=job_order)


def _bundle_job_order(bundle: Path | None, store_root: Path, job_order: dict[str, int]) -> int:
    if bundle is None:
        return -1
    try:
        parts = bundle.relative_to(store_root).parts
    except ValueError:
        return -1
    return job_order.get(parts[1], -1) if len(parts) >= _MIN_JOB_PATH_PARTS else -1


def count_step_limit_cells(run_cells: Mapping[tuple[str, str], Cell]) -> int:
    """Count verified cells in a route run whose train session hit step_safety_limit."""
    total = 0
    for cell in run_cells.values():
        if cell.report is None:
            continue
        train_session = cell.report.get("train_session")
        if isinstance(train_session, dict) and train_session.get("limit_reason") == (
            "step_safety_limit"
        ):
            total += 1
    return total


def merge_route_run_cells(
    ctx: RunBundleContext,
    route_run: tuple[str, Mapping[tuple[str, str], Cell], tuple[str, ...]],
    merged_cells: dict[tuple[str, str], Cell],
    route_stops: dict[tuple[str, str], JsonObject],
) -> None:
    """Merge a route run into merged_cells without hiding newer verified single-point runs."""
    route_id, run_cells, skipped_point_ids = route_run
    order = ctx.job_index.job_order
    root = ctx.store.root
    latest_max = max(
        (_bundle_job_order(cell.bundle, root, order) for cell in run_cells.values()), default=-1
    )
    for key, run_cell in run_cells.items():
        prior = merged_cells.get(key)
        if (
            prior is not None
            and prior.report is not None
            and (
                _bundle_job_order(prior.bundle, root, order)
                > _bundle_job_order(run_cell.bundle, root, order)
            )
        ):
            continue
        merged_cells[key] = run_cell
    route_key = plan_prefix(route_id)
    for point_id in skipped_point_ids:
        prior = merged_cells.get((route_key, point_id))
        if (
            prior is not None
            and prior.report is not None
            and _bundle_job_order(prior.bundle, root, order) > latest_max
        ):
            route_stops.pop((route_id, point_id), None)
            continue
        merged_cells[route_key, point_id] = Cell(
            None, None, None, None if prior is None else prior.correctness
        )


@dataclass(frozen=True, slots=True)
class RunBundleContext:
    """Read-only store and preparation lookup for verifying same-run point bundles."""

    store: FileStore
    job_index: StoreJobIndex
    plan_hashes: Mapping[str, str]
    base_cells: Mapping[tuple[str, str], Cell]


def _require_unlinked_bundle(store_root: Path, bundle_rel: str) -> Path:
    current = store_root
    for part in PurePosixPath(bundle_rel).parts:
        current = current / part
        if current.is_symlink():
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT",
                f"route run bundle {bundle_rel!r} must not traverse a symlink",
            )
    if not current.is_dir():
        raise BenchmarkError("BENCH_TRAINING_REPORT", f"route run bundle {bundle_rel!r} is missing")
    report_path = current / "report.json"
    if report_path.is_symlink() or not report_path.is_file():
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route run bundle {bundle_rel!r} lacks a regular report.json",
        )
    return current


def _verify_point_bundle_cell(
    ctx: RunBundleContext, route_id: str, point_id: str, bundle_rel: str
) -> Cell:
    try:
        validate_relative_path(bundle_rel, "route run result bundle")
    except BenchmarkError as caught_error:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT", f"route run bundle path {bundle_rel!r} is invalid"
        ) from caught_error
    plan_id = plan_identity(route_id, point_id)
    expected_hash = ctx.plan_hashes.get(plan_id)
    parts = PurePosixPath(bundle_rel).parts
    job_id = parts[1] if len(parts) == _BUNDLE_PATH_PARTS else ""
    expected_parent = (
        ctx.store.result_path(job_id, plan_id).relative_to(ctx.store.root).parts if job_id else ()
    )
    if (
        expected_hash is None
        or len(parts) != _BUNDLE_PATH_PARTS
        or parts[:3] != expected_parent
        or not parts[3].startswith("result-")
    ):
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route run bundle {bundle_rel!r} does not match point {point_id!r}",
        )
    job = ctx.job_index.succeeded_jobs.get((job_id, plan_id, expected_hash))
    if job is None:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route run bundle {bundle_rel!r} has no non-removed succeeded job for this plan; "
            "rerun run-training-plans for this preparation",
        )
    bundle_path = _require_unlinked_bundle(ctx.store.root, bundle_rel)
    report = load_json(
        bundle_path / "report.json", "result report", canonical=True, document_kind="report"
    )
    if report.get("job_id") != job_id or report.get("plan_id") != plan_id:
        raise BenchmarkError(
            "BENCH_TRAINING_REPORT",
            f"route run bundle {bundle_rel!r} report names a different job or plan",
        )
    attempt = job["latest_attempt_id"]
    started_ms = None if attempt is None else ctx.job_index.started_ms.get(str(attempt))
    base_cell = ctx.base_cells.get((plan_prefix(route_id), point_id))
    correctness = None if base_cell is None else base_cell.correctness
    return Cell(
        report,
        started_ms,
        None,
        correctness,
        load_reference_check(bundle_path),
        bundle_path,
    )


def load_run_point_cells(
    ctx: RunBundleContext,
    route_id: str,
    point_bundles: Mapping[str, str],
    admitted_ids: set[str],
) -> dict[tuple[str, str], Cell]:
    """Verify and load every point bundle recorded for one route run."""
    route_key = plan_prefix(route_id)
    run_cells: dict[tuple[str, str], Cell] = {}
    for point_id, bundle_rel in point_bundles.items():
        if point_id not in admitted_ids:
            raise BenchmarkError(
                "BENCH_TRAINING_REPORT",
                f"route run references unadmitted point {point_id!r}",
            )
        run_cells[route_key, point_id] = _verify_point_bundle_cell(
            ctx, route_id, point_id, bundle_rel
        )
    return run_cells


__all__ = [
    "RunBundleContext",
    "StoreJobIndex",
    "count_step_limit_cells",
    "load_run_point_cells",
    "merge_route_run_cells",
]
