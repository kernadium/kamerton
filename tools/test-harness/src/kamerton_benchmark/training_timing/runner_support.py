"""State containers, persistence, and summary assembly for training plan execution."""

from __future__ import annotations

import secrets
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    require_string,
)
from ..machine.measurement_fitness import ordered_machine_state_check_failures
from ..results.point_retries import ExitEvidence, classify_retry_trigger
from ..storage.store import FileStore
from ..time_budget.time_budget_core import POINT_WALL_TIME_LIMIT_REASON
from ..train_session.parameters import (
    STEP_SAFETY_LIMIT_REASON,
    TrainTimeBudget,
    did_not_finish_within_budget_text,
)
from . import ADMITTED, NOT_ATTEMPTED_AT_THIS_SIZE, TRAIN_SESSION_LABEL
from .forward_skip import (
    FORWARD_SKIP_ROW_TEXT,
    FORWARD_SKIP_SCHEMA,
    forward_skip_filename,
)
from .route_stops import (
    ROUTE_RUN_SCHEMA,
    ROUTE_STEP_SAFETY_STOP_LIMIT,
    ROUTE_STOP_DIRECTORY,
    ROUTE_STOP_SCHEMA,
    ROUTE_STOPPED_REASON,
    UNMEASURABLE_OUTCOME,
    PointTarget,
    route_run_filename,
    route_stop_filename,
)


@dataclass(frozen=True, slots=True)
class TrainingRunOptions:
    """Route selection and execution controls for run-training-plans."""

    routes: tuple[str, ...]
    retry_when_busy: bool
    dry_run: bool
    output_path: Path | None
    deferred_retries: bool = True
    forward_summaries: tuple[Path, ...] = ()


@dataclass(slots=True)
class RunCounters:
    executed: int = 0
    stopped: int = 0
    skipped: int = 0
    failed: int = 0


@dataclass(frozen=True, slots=True)
class RunContext:
    root: Path
    store: FileStore
    run_id: str
    index_sha256: str
    plan_hashes: dict[str, str]
    options: TrainingRunOptions
    counters: RunCounters


@dataclass(frozen=True, slots=True)
class ForwardSkipTarget:
    route_id: str
    point_id: str
    plan_id: str
    plan_sha256: str | None


@dataclass(slots=True)
class DeferredRouteState:
    route_id: str
    admitted_count: int
    point_bundles: dict[str, JsonValue]
    step_limit_stops: list[JsonObject]
    skipped_targets: list[PointTarget]
    skipped_points: list[tuple[int, PointTarget, Path]]
    entries: list[JsonValue]
    retry_candidates: list[tuple[int, PointTarget, Path]]
    forward_skipped_targets: list[tuple[ForwardSkipTarget, JsonObject]]
    forward_comparisons: dict[str, JsonValue]


def fresh_run_id() -> str:
    return f"run-{time.time_ns():020d}-{secrets.token_hex(6)}"


def select_training_routes(planned: dict[str, JsonObject], requested: tuple[str, ...]) -> list[str]:
    if requested:
        unknown = [route_id for route_id in requested if route_id not in planned]
        if unknown:
            raise BenchmarkError(
                "BENCH_TRAINING_RUN", "unknown training route(s): " + ", ".join(sorted(unknown))
            )
        return list(dict.fromkeys(requested))
    return [
        route_id
        for route_id, route in planned.items()
        if any(
            require_object(item, "point")["status"] in {ADMITTED, NOT_ATTEMPTED_AT_THIS_SIZE}
            for item in require_array(route["points"], "points")
        )
    ]


def route_admitted_points(
    route: JsonObject, ordered_profiles: list[JsonObject]
) -> list[tuple[str, JsonObject]]:
    by_id = {
        require_string(require_object(item, "point")["point_id"], "point_id"): require_object(
            item, "point"
        )
        for item in require_array(route["points"], "points")
    }
    admitted: list[tuple[str, JsonObject]] = []
    for profile in ordered_profiles:
        point_id = require_string(profile["point_id"], "point_id")
        point = by_id.get(point_id)
        if point is not None and point["status"] in {ADMITTED, NOT_ATTEMPTED_AT_THIS_SIZE}:
            admitted.append((point_id, point))
    return admitted


def forward_skipped_entry(point_id: str, plan_id: str, forward_evidence: JsonObject) -> JsonObject:
    return {
        "point_id": point_id,
        "plan_id": plan_id,
        "status": NOT_ATTEMPTED_AT_THIS_SIZE,
        "outcome": None,
        "reason": FORWARD_SKIP_ROW_TEXT,
        "result_bundle": None,
        "error_code": None,
        "forward_evidence": forward_evidence,
    }


def skipped_entry(target: PointTarget) -> JsonObject:
    return {
        "point_id": target.point_id,
        "plan_id": target.plan_id,
        "status": "skipped_after_route_stop",
        "outcome": UNMEASURABLE_OUTCOME,
        "reason": ROUTE_STOPPED_REASON,
        "result_bundle": None,
        "error_code": None,
    }


def planned_entry(
    point_id: str,
    plan_id: str,
    *,
    should_skip: bool,
    forward_evidence: JsonObject | None,
    forward_comparison: JsonObject | None,
) -> JsonObject:
    if should_skip and forward_evidence is not None:
        return forward_skipped_entry(point_id, plan_id, forward_evidence)
    entry: JsonObject = {
        "point_id": point_id,
        "plan_id": plan_id,
        "status": "planned",
        "outcome": None,
        "reason": None,
        "result_bundle": None,
        "error_code": None,
    }
    if forward_comparison is not None:
        entry["forward_comparison"] = forward_comparison
    return entry


def persist_route_run(ctx: RunContext, state: DeferredRouteState) -> None:
    run_dir = ctx.store.create_directory(ROUTE_STOP_DIRECTORY / ctx.run_id)
    triggers: list[JsonValue] = list(state.step_limit_stops[:ROUTE_STEP_SAFETY_STOP_LIMIT])
    for target in state.skipped_targets:
        stop_record: JsonObject = {
            "schema": ROUTE_STOP_SCHEMA,
            "run_id": ctx.run_id,
            "route_id": target.route_id,
            "point_id": target.point_id,
            "plan_id": target.plan_id,
            "plan_sha256": target.plan_sha256,
            "outcome": UNMEASURABLE_OUTCOME,
            "reason": ROUTE_STOPPED_REASON,
            "triggering_stops": triggers,
        }
        ctx.store.publish_once_json(
            run_dir / route_stop_filename(target.plan_id, target.plan_sha256), stop_record
        )
    for skip_target, evidence in state.forward_skipped_targets:
        skip_record: JsonObject = {
            "schema": FORWARD_SKIP_SCHEMA,
            "run_id": ctx.run_id,
            "route_id": skip_target.route_id,
            "point_id": skip_target.point_id,
            "plan_id": skip_target.plan_id,
            "index_sha256": ctx.index_sha256,
            "plan_sha256": skip_target.plan_sha256,
            "reason": FORWARD_SKIP_ROW_TEXT,
            "forward_evidence": evidence,
        }
        digest = (
            skip_target.plan_sha256 if skip_target.plan_sha256 is not None else ctx.index_sha256
        )
        ctx.store.publish_once_json(
            run_dir / forward_skip_filename(skip_target.plan_id, digest), skip_record
        )
    run_record: JsonObject = {
        "schema": ROUTE_RUN_SCHEMA,
        "run_id": ctx.run_id,
        "route_id": state.route_id,
        "index_sha256": ctx.index_sha256,
        "ended_at_second_step_safety_stop": (
            len(state.step_limit_stops) >= ROUTE_STEP_SAFETY_STOP_LIMIT
        ),
        "point_bundles": state.point_bundles,
        "skipped_point_ids": [target.point_id for target in state.skipped_targets],
        **(
            {
                "forward_skipped_point_ids": [
                    target.point_id for target, _ev in state.forward_skipped_targets
                ]
            }
            if state.forward_skipped_targets
            else {}
        ),
        **({"forward_comparisons": state.forward_comparisons} if state.forward_comparisons else {}),
    }
    ctx.store.publish_once_json(run_dir / route_run_filename(state.route_id), run_record)


def persist_route_states(ctx: RunContext, states: list[DeferredRouteState]) -> None:
    for state in states:
        has_records = (
            state.point_bundles
            or state.skipped_targets
            or state.forward_skipped_targets
            or state.admitted_count == 0
            or len(state.entries) == state.admitted_count
        )
        if has_records:
            persist_route_run(ctx, state)


def classify_completed_point(
    ctx: RunContext,
    target: PointTarget,
    attempt: JsonObject,
    step_limit_stops: list[JsonObject],
    started_ns: int,
) -> JsonObject:
    bundles = require_array(attempt["result_bundles"], "result_bundles")
    if len(bundles) != 1:
        raise BenchmarkError("BENCH_TRAINING_RUN", "training plan must produce one result bundle")
    bundle_rel = require_string(bundles[0], "result bundle")
    report = load_json(
        ctx.store.root / bundle_rel / "report.json",
        "cell report",
        canonical=True,
        document_kind="report",
    )
    train_session = require_object(report["train_session"], "train_session")
    outcome = require_string(train_session["outcome"], "train_session.outcome")
    limit_reason = train_session.get("limit_reason")
    point_reason: str | None
    if limit_reason == "step_safety_limit":
        ctx.counters.stopped += 1
        step_limit_stops.append(
            {
                "point_id": target.point_id,
                "plan_id": target.plan_id,
                "plan_sha256": target.plan_sha256,
                "result_bundle": bundle_rel,
            }
        )
        point_status, point_reason = "stopped_at_step_safety_limit", STEP_SAFETY_LIMIT_REASON
    elif limit_reason in {"scored_run_budget_seconds", POINT_WALL_TIME_LIMIT_REASON}:
        budget = TrainTimeBudget.from_parameters(
            require_object(report["measurement_parameters"], "parameters")
        )
        limit_seconds = (
            budget.point_wall_time_limit_seconds
            if limit_reason == POINT_WALL_TIME_LIMIT_REASON
            else budget.scored_run_budget_seconds
        )
        point_status = "stopped_at_scored_run_budget"
        point_reason = did_not_finish_within_budget_text(limit_seconds)
    else:
        raw_reason = report.get("reason")
        machine_failures = (
            ordered_machine_state_check_failures(
                [part.strip() for part in raw_reason.split(";") if part.strip()]
            )
            if isinstance(raw_reason, str)
            else ()
        )
        point_status = "completed"
        point_reason = "; ".join(machine_failures) if machine_failures else None
    return {
        "point_id": target.point_id,
        "plan_id": target.plan_id,
        "status": point_status,
        "outcome": outcome,
        "reason": point_reason,
        "result_bundle": bundle_rel,
        "error_code": None,
        "wall_duration_ns": max(1, time.perf_counter_ns() - started_ns),
    }


def training_retry_trigger(store: FileStore, entry: JsonObject) -> str | None:
    if entry.get("status") in {"planned", "skipped_after_route_stop", NOT_ATTEMPTED_AT_THIS_SIZE}:
        return None
    raw_code = entry.get("error_code")
    error_code = str(raw_code) if isinstance(raw_code, str) else None
    raw_reason = entry.get("reason")
    error_message = (
        str(raw_reason) if error_code is not None and isinstance(raw_reason, str) else None
    )
    # Failed/refused training entries keep ``result_bundle=None`` so export never publishes them,
    # while storing any retained bundle path under ``refused_result_bundle``. Read it here only so
    # a retry-blocking report (e.g. wrong_answer) still blocks Clause 9 crash retries; when
    # ``error_code`` is set, ``classify_retry_trigger`` never turns a report into a new retry.
    raw_bundle = entry.get("result_bundle") or entry.get("refused_result_bundle")
    report: JsonObject | None = None
    if isinstance(raw_bundle, str):
        report_path = store.root / raw_bundle / "report.json"
        if report_path.is_file():
            report = load_json(report_path, "cell report", canonical=True, document_kind="report")
    raw_exit = entry.get("exit_status")
    exit_status = raw_exit if type(raw_exit) is int else None
    return classify_retry_trigger(
        report,
        error_code=error_code,
        error_message=error_message,
        exit_evidence=ExitEvidence(
            exit_status=exit_status,
            has_valid_failed_report=entry.get("has_valid_failed_report") is True,
        ),
    )


def attach_prior_training_attempt(
    second_entry: JsonObject, first_entry: JsonObject, *, trigger: str
) -> JsonObject:
    return {
        **second_entry,
        "attempt_number": 2,
        "retry_trigger": trigger,
        "prior_attempt": {
            "attempt_number": 1,
            "status": first_entry["status"],
            "outcome": first_entry["outcome"],
            "reason": first_entry["reason"],
            "result_bundle": first_entry["result_bundle"],
            "error_code": first_entry["error_code"],
            **(
                {"exit_status": first_entry["exit_status"]}
                if type(first_entry.get("exit_status")) is int
                else {}
            ),
            **(
                {"wall_duration_ns": first_entry["wall_duration_ns"]}
                if type(first_entry.get("wall_duration_ns")) is int
                else {}
            ),
        },
    }


def build_training_run_summary(
    ctx: RunContext,
    states: list[DeferredRouteState],
    *,
    plans_identity: tuple[JsonObject, str | None],
    timing: tuple[str, int],
) -> JsonObject:
    plans_ref, source_commit = plans_identity
    run_started_utc, run_started_ns = timing
    route_entries: list[JsonValue] = [
        {
            "route_id": state.route_id,
            "ended_at_second_step_safety_stop": (
                len(state.step_limit_stops) >= ROUTE_STEP_SAFETY_STOP_LIMIT
            ),
            "step_safety_stop_count": len(state.step_limit_stops),
            "points": state.entries,
        }
        for state in states
    ]
    final_points = [
        require_object(entry, "point entry") for state in states for entry in state.entries
    ]
    return {
        "kind": "training_run",
        "run_id": ctx.run_id,
        "label": TRAIN_SESSION_LABEL,
        "dry_run": ctx.options.dry_run,
        **({"source_commit": source_commit} if source_commit is not None else {}),
        "training_plans": plans_ref,
        "routes": route_entries,
        "executed_count": ctx.counters.executed,
        "stopped_at_step_limit_count": sum(
            pt.get("status") == "stopped_at_step_safety_limit" for pt in final_points
        ),
        "skipped_after_route_stop_count": sum(
            pt.get("status") == "skipped_after_route_stop" for pt in final_points
        ),
        **(
            {
                "not_attempted_at_this_size_count": sum(
                    pt.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE for pt in final_points
                )
            }
            if any(pt.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE for pt in final_points)
            else {}
        ),
        "failed_count": sum(pt.get("status") == "failed" for pt in final_points),
        **(
            {
                "started_at_utc": run_started_utc,
                "finished_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
                "wall_duration_ns": max(1, time.perf_counter_ns() - run_started_ns),
            }
            if not ctx.options.dry_run
            else {}
        ),
    }
