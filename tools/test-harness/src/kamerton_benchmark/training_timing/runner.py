"""Route-level multi-point training execution with run-scoped step-safety-limit route stops."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
    require_string,
)
from ..preview.preview_page import write_page
from ..results.busy_retries import MACHINE_BUSY
from ..route_runner.tuning import execute_plan_in_store
from ..runtime.git_runner import checkout_head_commit
from ..storage.artifacts import file_record
from ..storage.store import FileStore
from . import NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity
from .forward_skip import resolve_forward_pass_condition, validate_forward_evidence_shape
from .route_stops import (
    ROUTE_STEP_SAFETY_STOP_LIMIT,
    PointTarget,
    indexed_plan_hashes,
    load_training_plans_index,
    ordered_training_profiles,
)
from .runner_support import (
    DeferredRouteState,
    ForwardSkipTarget,
    RunContext,
    RunCounters,
    TrainingRunOptions,
    attach_prior_training_attempt,
    build_training_run_summary,
    classify_completed_point,
    forward_skipped_entry,
    fresh_run_id,
    persist_route_run,
    persist_route_states,
    planned_entry,
    route_admitted_points,
    select_training_routes,
    skipped_entry,
    training_retry_trigger,
)


def _execute_training_point(
    ctx: RunContext,
    target: PointTarget,
    plan_path: Path,
    step_limit_stops: list[JsonObject],
    *,
    capture_busy: bool = False,
) -> JsonObject:
    started_ns = time.perf_counter_ns()
    try:
        attempt = execute_plan_in_store(
            ctx.root, ctx.store, plan_path, retry_when_busy=ctx.options.retry_when_busy
        )
    except BenchmarkError as error:
        if error.code == "BENCH_DESCENDANT_CLEANUP" or (
            error.code == MACHINE_BUSY and not capture_busy
        ):
            raise
        ctx.counters.failed += 1
        return {
            "point_id": target.point_id,
            "plan_id": target.plan_id,
            "status": "failed",
            "outcome": None,
            "reason": str(error),
            "result_bundle": None,
            "error_code": error.code,
            "wall_duration_ns": max(1, time.perf_counter_ns() - started_ns),
            **({"exit_status": error.exit_status} if error.exit_status is not None else {}),
            **({"has_valid_failed_report": True} if error.has_valid_failed_report else {}),
        }
    ctx.counters.executed += 1
    return classify_completed_point(ctx, target, attempt, step_limit_stops, started_ns)


def _resolve_point_forward_gate(
    ctx: RunContext, point: JsonObject
) -> tuple[bool, JsonObject | None, JsonObject | None]:
    """Return (skip_training, forward_evidence, forward_comparison) for one admitted point."""
    condition = point.get("forward_pass_condition")
    if ctx.options.forward_summaries and condition is not None:
        resolution = resolve_forward_pass_condition(
            ctx.root, condition, ctx.options.forward_summaries
        )
        if resolution.decision == "skip_training":
            return True, resolution.forward_evidence, None
        return False, None, resolution.forward_comparison
    staged_comparison = point.get("forward_comparison")
    if isinstance(staged_comparison, dict):
        return False, None, staged_comparison
    if condition is not None:
        resolution = resolve_forward_pass_condition(ctx.root, condition, ())
        return False, None, resolution.forward_comparison
    return False, None, None


def _run_route_point(
    ctx: RunContext, state: DeferredRouteState, point_id: str, point: JsonObject
) -> None:
    plan_id = plan_identity(state.route_id, point_id)
    if point["status"] == NOT_ATTEMPTED_AT_THIS_SIZE:
        evidence = validate_forward_evidence_shape(point.get("forward_evidence"))
        if not ctx.options.dry_run:
            state.forward_skipped_targets.append(
                (ForwardSkipTarget(state.route_id, point_id, plan_id, None), evidence)
            )
        state.entries.append(forward_skipped_entry(point_id, plan_id, evidence))
        return
    should_skip, forward_evidence, forward_comparison = _resolve_point_forward_gate(ctx, point)
    if ctx.options.dry_run:
        state.entries.append(
            planned_entry(
                point_id,
                plan_id,
                should_skip=should_skip,
                forward_evidence=forward_evidence,
                forward_comparison=forward_comparison,
            )
        )
        return
    target = PointTarget(state.route_id, point_id, plan_id, ctx.plan_hashes[plan_id])
    if should_skip and forward_evidence is not None:
        state.forward_skipped_targets.append(
            (
                ForwardSkipTarget(state.route_id, point_id, plan_id, target.plan_sha256),
                forward_evidence,
            )
        )
        state.entries.append(forward_skipped_entry(point_id, plan_id, forward_evidence))
        return
    plan_ref = require_object(point["plan"], "indexed plan")
    plan_path = ctx.root / require_string(plan_ref["path"], "indexed plan path")
    if len(state.step_limit_stops) >= ROUTE_STEP_SAFETY_STOP_LIMIT:
        ctx.counters.skipped += 1
        state.skipped_targets.append(target)
        state.skipped_points.append((len(state.entries), target, plan_path))
        skipped_row = skipped_entry(target)
        if forward_comparison is not None:
            skipped_row["forward_comparison"] = forward_comparison
            state.forward_comparisons[point_id] = forward_comparison
        state.entries.append(skipped_row)
        return
    entry = _execute_training_point(
        ctx, target, plan_path, state.step_limit_stops, capture_busy=ctx.options.deferred_retries
    )
    if forward_comparison is not None:
        entry["forward_comparison"] = forward_comparison
        state.forward_comparisons[point_id] = forward_comparison
    if entry["result_bundle"] is not None:
        state.point_bundles[point_id] = entry["result_bundle"]
    state.retry_candidates.append((len(state.entries), target, plan_path))
    state.entries.append(entry)


def _run_route(
    ctx: RunContext, route_id: str, admitted: list[tuple[str, JsonObject]]
) -> DeferredRouteState:
    state = DeferredRouteState(
        route_id=route_id,
        admitted_count=len(admitted),
        point_bundles={},
        step_limit_stops=[],
        skipped_targets=[],
        skipped_points=[],
        entries=[],
        retry_candidates=[],
        forward_skipped_targets=[],
        forward_comparisons={},
    )
    cleanup_failed = False
    try:
        for point_id, point in admitted:
            _run_route_point(ctx, state, point_id, point)
    except BenchmarkError as error:
        if error.code == "BENCH_DESCENDANT_CLEANUP":
            cleanup_failed = True
        raise
    finally:
        if (
            not ctx.options.dry_run
            and not ctx.options.deferred_retries
            and not cleanup_failed
            and (
                state.point_bundles
                or state.skipped_targets
                or state.forward_skipped_targets
                or not admitted
                or len(state.entries) == len(admitted)
            )
        ):
            persist_route_run(ctx, state)
    return state


def _update_step_limit_stops(
    stops: list[JsonObject], point_id: str, replacement: list[JsonObject]
) -> None:
    for idx, stop in enumerate(stops):
        if stop.get("point_id") == point_id:
            if replacement:
                stops[idx] = replacement[0]
            else:
                stops.pop(idx)
            return
    if replacement:
        stops.append(replacement[0])


def _retry_candidates(
    ctx: RunContext,
    state: DeferredRouteState,
    candidates: list[tuple[int, PointTarget, Path]],
    retried: set[str],
) -> None:
    for point_index, target, plan_path in candidates:
        if target.point_id in retried:
            continue
        first_entry = require_object(state.entries[point_index], "first attempt entry")
        trigger = training_retry_trigger(ctx.store, first_entry)
        if trigger is None:
            continue
        retried.add(target.point_id)
        second_stops: list[JsonObject] = []
        second_entry = _execute_training_point(
            ctx, target, plan_path, second_stops, capture_busy=True
        )
        if "forward_comparison" in first_entry:
            second_entry["forward_comparison"] = first_entry["forward_comparison"]
        linked = attach_prior_training_attempt(second_entry, first_entry, trigger=trigger)
        state.entries[point_index] = linked
        _update_step_limit_stops(state.step_limit_stops, target.point_id, second_stops)
        if linked["result_bundle"] is not None:
            state.point_bundles[target.point_id] = linked["result_bundle"]
        else:
            state.point_bundles.pop(target.point_id, None)


def _resume_unblocked_skipped_points(
    ctx: RunContext, state: DeferredRouteState, retried: set[str]
) -> None:
    pending = list(state.skipped_points)
    while pending and len(state.step_limit_stops) < ROUTE_STEP_SAFETY_STOP_LIMIT:
        remaining_points: list[tuple[int, PointTarget, Path]] = []
        resumed_candidates: list[tuple[int, PointTarget, Path]] = []
        for point_index, target, plan_path in pending:
            if len(state.step_limit_stops) >= ROUTE_STEP_SAFETY_STOP_LIMIT:
                remaining_points.append((point_index, target, plan_path))
                continue
            entry = _execute_training_point(
                ctx, target, plan_path, state.step_limit_stops, capture_busy=True
            )
            previous = require_object(state.entries[point_index], "skipped point entry")
            if "forward_comparison" in previous:
                entry["forward_comparison"] = previous["forward_comparison"]
            state.entries[point_index] = entry
            if entry["result_bundle"] is not None:
                state.point_bundles[target.point_id] = entry["result_bundle"]
            resumed_candidates.append((point_index, target, plan_path))
        if resumed_candidates:
            _retry_candidates(ctx, state, resumed_candidates, retried)
        pending = remaining_points
    state.skipped_points = pending
    state.skipped_targets = [target for _idx, target, _path in pending]


def _run_deferred_retries(ctx: RunContext, states: list[DeferredRouteState]) -> None:
    cleanup_failed = False
    try:
        for state in states:
            retried: set[str] = set()
            _retry_candidates(ctx, state, state.retry_candidates, retried)
            if state.skipped_points and len(state.step_limit_stops) < ROUTE_STEP_SAFETY_STOP_LIMIT:
                _resume_unblocked_skipped_points(ctx, state, retried)
    except BenchmarkError as error:
        if error.code == "BENCH_DESCENDANT_CLEANUP":
            cleanup_failed = True
        raise
    finally:
        if not cleanup_failed:
            persist_route_states(ctx, states)


def run_training_plans(
    root: Path, store: FileStore, index_path: Path, options: TrainingRunOptions
) -> JsonObject:
    """Run admitted training plans smallest-to-largest per route; end a route after its 2nd stop."""
    _index, profiles, planned = load_training_plans_index(index_path)
    plan_hashes = indexed_plan_hashes(root, planned)
    selected_routes = select_training_routes(planned, options.routes)
    source_commit = checkout_head_commit(root)
    ordered = ordered_training_profiles(profiles)
    plans_ref = file_record(root, index_path)
    ctx = RunContext(
        root,
        store,
        fresh_run_id(),
        require_string(plans_ref["sha256"], "plans sha256"),
        plan_hashes,
        options,
        RunCounters(),
    )
    timing = (datetime.now(UTC).isoformat().replace("+00:00", "Z"), time.perf_counter_ns())
    states = [
        _run_route(ctx, route_id, route_admitted_points(planned[route_id], ordered))
        for route_id in selected_routes
    ]
    if options.deferred_retries and not options.dry_run:
        _run_deferred_retries(ctx, states)
    summary = build_training_run_summary(
        ctx,
        states,
        plans_identity=(plans_ref, source_commit),
        timing=timing,
    )
    if options.output_path is not None:
        summary["summary"] = write_page(
            options.output_path, canonical_json_bytes(summary).decode("utf-8")
        )
    return summary


__all__ = ["TrainingRunOptions", "run_training_plans"]
