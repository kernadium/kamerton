"""Training attempt classification, adoption, route-stop persistence, and summaries."""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from ..hardware_limits.campaign_probe_state import atomic_write_canonical_json
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    read_regular_file,
    require_object,
    require_string,
)
from ..route_runner import tuning
from ..route_runner.tuning import AttemptDispatchBinding
from ..storage.store import FileStore
from ..training_timing import NOT_ATTEMPTED_AT_THIS_SIZE, TRAIN_SESSION_LABEL, plan_identity
from ..training_timing.route_stops import ROUTE_STEP_SAFETY_STOP_LIMIT, PointTarget
from ..training_timing.runner_support import (
    DeferredRouteState,
    ForwardSkipTarget,
    RunContext,
    RunCounters,
    TrainingRunOptions,
    attach_prior_training_attempt,
    classify_completed_point,
    persist_route_states,
)
from .selection import CampaignRoute
from .stage_common import (
    entry_total_wall_ns,
    record_written_summary,
    stage_summary_timing,
)
from .state import STAGE_TRAIN_B16K, StageRuntime, bind_running_attempt, stage_routes
from .training_plans import (
    TRAIN_POINT_ID,
    TRAINING_SUMMARY_FILENAME,
)
from .training_tuning import (
    TrainingFillOutcome,
    attach_training_fill_receipt,
    existing_training_fill_receipt,
    relative_receipt_path,
    run_training_tuning_fill,
    verify_training_replay_evidence,
)

type BoundTrainingExecutor = Callable[[CampaignRoute, Path, int, str], JsonObject]


def build_training_entry_from_attempt(
    root: Path,
    store: FileStore,
    route_id: str,
    terminal_attempt: JsonObject,
    *,
    plan_and_start: tuple[str, int | None] = ("", None),
) -> JsonObject:
    """Classify a completed succeeded FileStore training attempt into a canonical point entry."""
    plan_sha256, started_ns = plan_and_start
    plan_id = plan_identity(route_id, TRAIN_POINT_ID)
    target = PointTarget(route_id, TRAIN_POINT_ID, plan_id, plan_sha256)
    ctx = RunContext(
        root=root,
        store=store,
        run_id="adopted",
        index_sha256="",
        plan_hashes={plan_id: plan_sha256},
        options=TrainingRunOptions((), False, False, None, True, ()),
        counters=RunCounters(),
    )
    stops: list[JsonObject] = []
    entry = classify_completed_point(
        ctx, target, terminal_attempt, stops, started_ns or time.perf_counter_ns()
    )
    raw_wall = terminal_attempt.get("scheduler_wall_duration_ns")
    if started_ns is None and type(raw_wall) is int and raw_wall > 0:
        entry["wall_duration_ns"] = raw_wall
    if isinstance(terminal_attempt.get("job_id"), str):
        entry["job_id"] = terminal_attempt["job_id"]
    if isinstance(terminal_attempt.get("attempt_id"), str):
        entry["attempt_id"] = terminal_attempt["attempt_id"]
    return entry


def _first_bundle_rel(attempt: JsonObject | None) -> str | None:
    if attempt is None:
        return None
    raw_bundles = attempt.get("result_bundles")
    if isinstance(raw_bundles, list) and raw_bundles and isinstance(raw_bundles[0], str):
        return raw_bundles[0]
    return None


def _attempt_metadata(attempt: JsonObject | None) -> JsonObject:
    if attempt is None:
        return {}
    meta: JsonObject = {}
    for key in ("job_id", "attempt_id"):
        if isinstance(attempt.get(key), str):
            meta[key] = attempt[key]
    if type(attempt.get("exit_status")) is int:
        meta["exit_status"] = attempt["exit_status"]
    return meta


def build_failed_training_entry_from_attempt(
    route_id: str,
    terminal_attempt: JsonObject,
    *,
    error: BenchmarkError | None = None,
    training_fill_receipt: str | None = None,
) -> JsonObject:
    """Build a canonical failed training entry when adopting a terminal failed FileStore attempt."""
    raw_wall = terminal_attempt.get("scheduler_wall_duration_ns")
    reason = (
        str(error)
        if error is not None
        else str(
            terminal_attempt.get("error_message")
            or terminal_attempt.get("error_code")
            or "attempt failed"
        )
    )
    refused_bundle = _first_bundle_rel(terminal_attempt)
    entry: JsonObject = {
        "point_id": TRAIN_POINT_ID,
        "plan_id": plan_identity(route_id, TRAIN_POINT_ID),
        "status": "failed",
        "outcome": None,
        "reason": reason,
        "result_bundle": None,
        "error_code": (
            error.code
            if error is not None
            else terminal_attempt.get("error_code") or "BENCH_ENGINE_FAILED"
        ),
        "wall_duration_ns": raw_wall if type(raw_wall) is int and raw_wall > 0 else 1,
        **_attempt_metadata(terminal_attempt),
    }
    if refused_bundle is not None:
        entry["refused_result_bundle"] = refused_bundle
    if terminal_attempt.get("has_valid_failed_report") is True:
        entry["has_valid_failed_report"] = True
    if training_fill_receipt is not None:
        entry["training_fill_receipt"] = training_fill_receipt
    return entry


def training_error_entry(
    plan_id: str,
    error: BenchmarkError,
    *,
    started_ns: int,
    attempt: JsonObject | None = None,
    training_fill_receipt: str | None = None,
) -> JsonObject:
    """Build a canonical failed or interrupted training entry from a BenchmarkError."""
    interrupted = error.code == "BENCH_CANCELLED"
    refused_bundle = _first_bundle_rel(attempt)
    entry: JsonObject = {
        "point_id": TRAIN_POINT_ID,
        "plan_id": plan_id,
        "status": "interrupted" if interrupted else "failed",
        "outcome": None,
        "reason": str(error),
        "result_bundle": None,
        "error_code": error.code,
        **_attempt_metadata(attempt),
    }
    if refused_bundle is not None:
        entry["refused_result_bundle"] = refused_bundle
    if training_fill_receipt is not None:
        entry["training_fill_receipt"] = training_fill_receipt
    if not interrupted:
        entry["wall_duration_ns"] = max(1, time.perf_counter_ns() - started_ns)
        if error.exit_status is not None:
            entry["exit_status"] = error.exit_status
        if error.has_valid_failed_report:
            entry["has_valid_failed_report"] = True
    return entry


def make_default_training_executor(
    runtime: StageRuntime,
    plan_sha256: str,
    tuning_store: Path,
) -> BoundTrainingExecutor:
    """Return a strictly typed default FileStore executor bound to campaign-owned attempt IDs."""

    def _execute(
        route: CampaignRoute, plan_path: Path, attempt_number: int, run_request_id: str
    ) -> JsonObject:
        started_ns = time.perf_counter_ns()
        plan_id = plan_identity(route.route_id, TRAIN_POINT_ID)
        dispatch = AttemptDispatchBinding(
            run_request_id=run_request_id,
            on_attempt_started=lambda job_id, att_id, dispatched_plan, sha: bind_running_attempt(
                runtime.handle,
                (STAGE_TRAIN_B16K, route.route_id),
                (job_id, att_id, dispatched_plan, sha),
            ),
        )
        fill_outcome: TrainingFillOutcome | None = None
        attempt: JsonObject | None = None
        try:
            fill_outcome = run_training_tuning_fill(
                runtime,
                route,
                plan_path,
                tuning_store,
                attempt_number=attempt_number,
            )
            attempt = tuning.execute_plan_in_store(
                runtime.root, runtime.store, plan_path, retry_when_busy=False, dispatch=dispatch
            )
            verify_training_replay_evidence(
                runtime.store, route, attempt, tuning_store, fill_outcome
            )
        except BenchmarkError as error:
            receipt_path = (
                fill_outcome.receipt_path
                if fill_outcome is not None
                else existing_training_fill_receipt(
                    runtime.root, runtime.store, route, plan_path, tuning_store
                )
            )
            return training_error_entry(
                plan_id,
                error,
                started_ns=started_ns,
                attempt=attempt,
                training_fill_receipt=relative_receipt_path(runtime.store, receipt_path),
            )
        return attach_training_fill_receipt(
            build_training_entry_from_attempt(
                runtime.root,
                runtime.store,
                route.route_id,
                attempt,
                plan_and_start=(plan_sha256, started_ns),
            ),
            relative_receipt_path(runtime.store, fill_outcome.receipt_path),
        )

    return _execute


def authoritative_training_entry(record: JsonObject) -> JsonObject | None:
    """Return the authoritative summary entry (attempt_2 + prior, attempt_1, or Clause 4b skip)."""
    attempt_1, attempt_2 = record.get("attempt_1"), record.get("attempt_2")
    if isinstance(attempt_2, dict) and isinstance(attempt_1, dict):
        trigger = record.get("retry_trigger")
        return attach_prior_training_attempt(
            attempt_2, attempt_1, trigger=trigger if isinstance(trigger, str) else "retry"
        )
    if isinstance(attempt_1, dict):
        return attempt_1
    skipped = record.get("clause_4b_skip_entry")
    return skipped if isinstance(skipped, dict) else None


def build_route_stop_state(
    route_id: str, record: JsonObject, plan_sha: str | None
) -> DeferredRouteState:
    """Construct the DeferredRouteState needed to persist training-route-stops records."""
    entry = authoritative_training_entry(record)
    point_bundles: dict[str, JsonValue] = {}
    forward_skipped: list[tuple[ForwardSkipTarget, JsonObject]] = []
    forward_comparisons: dict[str, JsonValue] = {}
    plan_id = plan_identity(route_id, TRAIN_POINT_ID)
    if entry is not None:
        if entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE and isinstance(
            entry.get("forward_evidence"), dict
        ):
            forward_skipped.append(
                (
                    ForwardSkipTarget(route_id, TRAIN_POINT_ID, plan_id, plan_sha),
                    require_object(entry["forward_evidence"], "forward_evidence"),
                )
            )
        elif isinstance(entry.get("result_bundle"), str):
            point_bundles[TRAIN_POINT_ID] = entry["result_bundle"]
        if isinstance(entry.get("forward_comparison"), dict):
            forward_comparisons[TRAIN_POINT_ID] = entry["forward_comparison"]
    return DeferredRouteState(
        route_id=route_id,
        admitted_count=1,
        point_bundles=point_bundles,
        step_limit_stops=[],
        skipped_targets=[],
        skipped_points=[],
        entries=[entry] if entry is not None else [],
        retry_candidates=[],
        forward_skipped_targets=forward_skipped,
        forward_comparisons=forward_comparisons,
    )


TRAINING_ROUTE_SUMMARIES_DIR = "training-route-summaries"


def _write_route_training_summary(
    resolved_store: Path,
    state: JsonObject,
    run_id: str,
    deferred: DeferredRouteState,
) -> None:
    plans_map = require_object(state["training_plans"], "campaign training_plans")
    plan_meta = plans_map.get(deferred.route_id)
    if not isinstance(plan_meta, dict) or not deferred.entries:
        return
    index_path = Path(require_string(plan_meta.get("index_path"), "training plan index_path"))
    index_sha = require_string(plan_meta.get("sha256"), "training plan sha256")
    byte_count = len(read_regular_file(index_path))
    step_stops = sum(
        isinstance(entry, dict) and entry.get("status") == "stopped_at_step_safety_limit"
        for entry in deferred.entries
    )
    summary: JsonObject = {
        "kind": "training_run",
        "run_id": run_id,
        "label": TRAIN_SESSION_LABEL,
        "dry_run": False,
        "training_plans": {
            "path": str(index_path),
            "sha256": index_sha,
            "byte_count": byte_count,
        },
        "routes": [
            {
                "route_id": deferred.route_id,
                "ended_at_second_step_safety_stop": step_stops >= ROUTE_STEP_SAFETY_STOP_LIMIT,
                "step_safety_stop_count": step_stops,
                "points": list(deferred.entries),
            }
        ],
    }
    target = resolved_store / TRAINING_ROUTE_SUMMARIES_DIR / f"{deferred.route_id}.json"
    atomic_write_canonical_json(target, summary)


def persist_training_route_stops(
    runtime: StageRuntime,
    run_id: str,
    route_states: list[tuple[str, DeferredRouteState]],
) -> None:
    """Persist training-route-stops, Clause 4b skips, and per-route verified summaries."""
    resolved_store = runtime.store.root.resolve(strict=True)
    for index_sha, deferred in route_states:
        if not index_sha:
            continue
        ctx = RunContext(
            root=runtime.root,
            store=runtime.store,
            run_id=run_id,
            index_sha256=index_sha,
            plan_hashes={},
            options=TrainingRunOptions((), False, False, None, True, ()),
            counters=RunCounters(),
        )
        persist_route_states(ctx, [deferred])
        _write_route_training_summary(resolved_store, runtime.handle.state, run_id, deferred)


def write_training_stage_summary(
    resolved_store: Path,
    state: JsonObject,
    run_id: str,
    timing: tuple[str, int, bool, int],
) -> Path | None:
    """Write canonical training-summary.json bound to exact journal state and file digest."""
    routes_map = stage_routes(state, STAGE_TRAIN_B16K)
    route_rows: list[JsonValue] = []
    final_points: list[JsonObject] = []
    entries_sum = 0
    for route_id in sorted(routes_map):
        entry = authoritative_training_entry(require_object(routes_map[route_id], route_id))
        if entry is None:
            continue
        final_points.append(entry)
        if entry.get("status") != NOT_ATTEMPTED_AT_THIS_SIZE or entry.get("prior_attempt"):
            entries_sum += entry_total_wall_ns(entry)
        step_stops = 1 if entry.get("status") == "stopped_at_step_safety_limit" else 0
        route_rows.append(
            {
                "route_id": route_id,
                "ended_at_second_step_safety_stop": step_stops >= ROUTE_STEP_SAFETY_STOP_LIMIT,
                "step_safety_stop_count": step_stops,
                "points": [entry],
            }
        )
    if not final_points:
        return None
    started_utc, started_ns, single_invocation, executed = timing
    stage_obj = require_object(
        require_object(state["stages"], "stages")[STAGE_TRAIN_B16K], STAGE_TRAIN_B16K
    )
    raw_prior = stage_obj.get("accumulated_wall_ns")
    prior_wall = raw_prior if type(raw_prior) is int and raw_prior > 0 else 0
    wall_ns, utc_start, utc_end = stage_summary_timing(
        entries_sum,
        (started_utc, started_ns),
        single_invocation=single_invocation,
        prior_wall_ns=prior_wall,
        executed=executed,
    )
    stage_obj["accumulated_wall_ns"] = wall_ns
    source_commit = state.get("source_commit")
    not_attempted = sum(pt.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE for pt in final_points)
    summary: JsonObject = {
        "kind": "training_run",
        "run_id": run_id,
        "label": TRAIN_SESSION_LABEL,
        "dry_run": False,
        **({"source_commit": source_commit} if isinstance(source_commit, str) else {}),
        "routes": route_rows,
        "executed_count": sum(
            pt.get("status")
            in {"completed", "stopped_at_step_safety_limit", "stopped_at_scored_run_budget"}
            for pt in final_points
        ),
        "stopped_at_step_limit_count": sum(
            pt.get("status") == "stopped_at_step_safety_limit" for pt in final_points
        ),
        "skipped_after_route_stop_count": 0,
        **({"not_attempted_at_this_size_count": not_attempted} if not_attempted else {}),
        "failed_count": sum(pt.get("status") == "failed" for pt in final_points),
        **({"started_at_utc": utc_start} if utc_start is not None else {}),
        **({"finished_at_utc": utc_end} if utc_end is not None else {}),
        "wall_duration_ns": wall_ns,
    }
    summary_path = resolved_store / TRAINING_SUMMARY_FILENAME
    atomic_write_canonical_json(summary_path, summary)
    record_written_summary(stage_obj, summary_path)
    return summary_path


__all__ = [
    "TRAINING_ROUTE_SUMMARIES_DIR",
    "BoundTrainingExecutor",
    "authoritative_training_entry",
    "build_failed_training_entry_from_attempt",
    "build_route_stop_state",
    "build_training_entry_from_attempt",
    "make_default_training_executor",
    "persist_training_route_stops",
    "training_error_entry",
    "write_training_stage_summary",
]
