"""Training workload stage with cached plan reuse, Clause 4b skips, setup isolation, Clause 9."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object
from ..route_runner.tuning import scoped_tuning_environment
from ..training_timing import NOT_ATTEMPTED_AT_THIS_SIZE, plan_identity
from ..training_timing.plan_writer import prepare_training_plans
from ..training_timing.route_stops import ROUTE_STOP_DIRECTORY, route_run_filename
from ..training_timing.runner_support import DeferredRouteState, training_retry_trigger
from .recovery import expected_point_plan_id
from .selection import CampaignRoute
from .stage_common import ensure_stage_run_id, summary_matches_journal, utc_now
from .state import (
    STAGE_TRAIN_B16K,
    AttemptOutcome,
    StageRuntime,
    get_or_create_route_record,
    is_pass1_complete,
    mark_attempt_running,
    needs_pass2_retry,
    record_attempt_result,
    record_operator_interruption,
    save_campaign_state,
)
from .training_plans import (
    FATAL_TRAINING_PREP_CODES,
    TRAIN_POINT_ID,
    TRAINING_SUMMARY_FILENAME,
    ResolvedTrainingInput,
    TrainingAttemptExecutor,
    TrainingPlanPrepFn,
    TrainingStageConfig,
    TrainingStageHooks,
    TrainingStageResult,
    resolve_cached_route_plan_ref,
    resolve_route_training_input,
    training_tuning_env,
)
from .training_support import (
    TRAINING_ROUTE_SUMMARIES_DIR,
    BoundTrainingExecutor,
    build_failed_training_entry_from_attempt,
    build_route_stop_state,
    build_training_entry_from_attempt,
    make_default_training_executor,
    persist_training_route_stops,
    training_error_entry,
    write_training_stage_summary,
)


@dataclass(slots=True)
class _TrainingPassState:
    runtime: StageRuntime
    config: TrainingStageConfig
    prepare_fn: TrainingPlanPrepFn
    execute_hook: TrainingAttemptExecutor | None
    resolved_plans: dict[str, tuple[str, Path, str]] = field(default_factory=dict)
    stop_states: list[tuple[str, DeferredRouteState]] = field(default_factory=list)


def _bind_training_executor(pass_state: _TrainingPassState, plan_sha: str) -> BoundTrainingExecutor:
    if pass_state.execute_hook is not None:
        hook = pass_state.execute_hook
        return lambda route, plan_path, attempt, _req_id: hook(route, plan_path, attempt)
    return make_default_training_executor(
        pass_state.runtime, plan_sha, pass_state.config.tuning_store
    )


def _run_training_attempt_guarded(
    route: CampaignRoute,
    plan_and_attempt: tuple[Path, int, str],
    tuning_store: Path,
    executor: BoundTrainingExecutor,
) -> tuple[JsonObject | None, bool]:
    plan_path, attempt_number, run_request_id = plan_and_attempt
    env_store, env_phase = training_tuning_env(route, tuning_store)
    try:
        with scoped_tuning_environment(env_store, env_phase):
            entry = executor(route, plan_path, attempt_number, run_request_id)
    except KeyboardInterrupt:
        return None, True
    if entry.get("status") == "interrupted":
        return None, True
    return entry, False


def _resolve_training_input_guarded(
    pass_state: _TrainingPassState,
    route: CampaignRoute,
    *,
    attempt_number: int = 1,
) -> tuple[ResolvedTrainingInput | None, JsonObject | None, bool]:
    """Resolve training input while isolating route-local setup errors from fatal refusals."""
    started_ns = time.perf_counter_ns()
    plan_id = plan_identity(route.route_id, TRAIN_POINT_ID)
    try:
        resolved = resolve_route_training_input(
            pass_state.runtime,
            route,
            pass_state.config,
            pass_state.prepare_fn,
            attempt_number=attempt_number,
        )
    except KeyboardInterrupt:
        return None, None, True
    except BenchmarkError as error:
        if error.code == "BENCH_CANCELLED":
            return None, None, True
        if error.code in FATAL_TRAINING_PREP_CODES:
            raise
        return None, training_error_entry(plan_id, error, started_ns=started_ns), False
    if pass_state.runtime.stopped():
        return None, None, True
    return resolved, None, False


def _record_training_skip(
    pass_state: _TrainingPassState,
    route: CampaignRoute,
    resolved: ResolvedTrainingInput,
    attempt_number: int,
) -> None:
    assert resolved.skip_entry is not None
    rt = pass_state.runtime
    record = get_or_create_route_record(rt.handle.state, STAGE_TRAIN_B16K, route.route_id)
    if resolved.skip_entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE and attempt_number == 1:
        record["clause_4b_skip_entry"] = resolved.skip_entry
        record["clause_4b_plan_sha256"] = resolved.plan_sha
        record["status"] = "finished"
        record["final_outcome"] = {
            "status": "skipped_forward_clause_4b",
            "authoritative_attempt": None,
        }
        save_campaign_state(rt.handle.path, rt.handle.state)
        pass_state.stop_states.append(
            (resolved.index_sha, build_route_stop_state(route.route_id, record, resolved.plan_sha))
        )
        return
    trigger = training_retry_trigger(rt.store, resolved.skip_entry) if attempt_number == 1 else None
    record_attempt_result(
        rt.handle,
        STAGE_TRAIN_B16K,
        route.route_id,
        AttemptOutcome(
            attempt_number=attempt_number,
            attempt_record=resolved.skip_entry,
            retry_trigger=trigger,
        ),
        bundle_roots=(rt.root, rt.store.root.resolve(strict=True)),
    )
    if trigger is None:
        pass_state.stop_states.append(
            (resolved.index_sha, build_route_stop_state(route.route_id, record, resolved.plan_sha))
        )


def _maybe_recover_route_stop_state(
    pass_state: _TrainingPassState, route: CampaignRoute, record: JsonObject
) -> None:
    resolved_store = pass_state.runtime.store.root.resolve(strict=True)
    route_summary = resolved_store / TRAINING_ROUTE_SUMMARIES_DIR / f"{route.route_id}.json"
    stage_obj = require_object(
        require_object(pass_state.runtime.handle.state["stages"], "stages")[STAGE_TRAIN_B16K],
        STAGE_TRAIN_B16K,
    )
    raw_run_id = stage_obj.get("run_id")
    route_run_missing = (
        not isinstance(raw_run_id, str)
        or not raw_run_id
        or not (
            resolved_store / ROUTE_STOP_DIRECTORY / raw_run_id / route_run_filename(route.route_id)
        ).is_file()
    )
    if route_summary.is_file() and not route_summary.is_symlink() and not route_run_missing:
        return
    cached_ref = resolve_cached_route_plan_ref(pass_state.runtime, route.route_id)
    if cached_ref is None:
        return
    index_sha, plan_sha = cached_ref
    if plan_sha is None and isinstance(record.get("clause_4b_plan_sha256"), str):
        plan_sha = str(record["clause_4b_plan_sha256"])
    pass_state.stop_states.append(
        (index_sha, build_route_stop_state(route.route_id, record, plan_sha))
    )


def _reuse_pass1_route(
    pass_state: _TrainingPassState, route: CampaignRoute, record: JsonObject
) -> tuple[int, bool, bool]:
    plans_map = require_object(pass_state.runtime.handle.state["training_plans"], "training_plans")
    if record.get("final_outcome") is not None:
        if route.route_id in plans_map:
            _maybe_recover_route_stop_state(pass_state, route, record)
        return 0, True, False
    if route.route_id in plans_map:
        resolved = resolve_route_training_input(
            pass_state.runtime, route, pass_state.config, pass_state.prepare_fn
        )
        if resolved.plan_path is not None and resolved.plan_sha is not None:
            pass_state.resolved_plans[route.route_id] = (
                resolved.index_sha,
                resolved.plan_path,
                resolved.plan_sha,
            )
    return 0, False, False


def _run_training_pass1_route(
    pass_state: _TrainingPassState, route: CampaignRoute
) -> tuple[int, bool, bool]:
    """Run Pass 1 for one route; return (executed_delta, skipped_finished, stopped_now)."""
    rt = pass_state.runtime
    resolved_store = rt.store.root.resolve(strict=True)
    record = get_or_create_route_record(rt.handle.state, STAGE_TRAIN_B16K, route.route_id)
    if is_pass1_complete(record):
        return _reuse_pass1_route(pass_state, route, record)
    resolved, setup_error, interrupted = _resolve_training_input_guarded(
        pass_state, route, attempt_number=1
    )
    if interrupted:
        return 0, False, True
    if setup_error is not None:
        trigger = training_retry_trigger(rt.store, setup_error)
        record_attempt_result(
            rt.handle,
            STAGE_TRAIN_B16K,
            route.route_id,
            AttemptOutcome(attempt_number=1, attempt_record=setup_error, retry_trigger=trigger),
            bundle_roots=(rt.root, resolved_store),
        )
        return 1, False, rt.stopped()
    assert resolved is not None
    if resolved.skip_entry is not None:
        _record_training_skip(pass_state, route, resolved, attempt_number=1)
        is_clause_4b = resolved.skip_entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE
        return (0 if is_clause_4b else 1), False, rt.stopped()
    assert resolved.plan_path is not None and resolved.plan_sha is not None
    pass_state.resolved_plans[route.route_id] = (
        resolved.index_sha,
        resolved.plan_path,
        resolved.plan_sha,
    )
    executor = _bind_training_executor(pass_state, resolved.plan_sha)
    expected_plan = expected_point_plan_id(STAGE_TRAIN_B16K, route)
    run_request_id = mark_attempt_running(
        rt.handle, (STAGE_TRAIN_B16K, route.route_id, 1), (expected_plan, resolved.plan_sha)
    )
    entry, interrupted_run = _run_training_attempt_guarded(
        route, (resolved.plan_path, 1, run_request_id), pass_state.config.tuning_store, executor
    )
    if interrupted_run or entry is None:
        record_operator_interruption(rt.handle, STAGE_TRAIN_B16K, route.route_id, 1)
        return 0, False, True
    if resolved.forward_comparison is not None:
        entry["forward_comparison"] = resolved.forward_comparison
    trigger = training_retry_trigger(rt.store, entry)
    record_attempt_result(
        rt.handle,
        STAGE_TRAIN_B16K,
        route.route_id,
        AttemptOutcome(attempt_number=1, attempt_record=entry, retry_trigger=trigger),
        bundle_roots=(rt.root, resolved_store),
    )
    if trigger is None:
        pass_state.stop_states.append(
            (resolved.index_sha, build_route_stop_state(route.route_id, record, resolved.plan_sha))
        )
    return 1, False, rt.stopped()


def _run_training_pass1(
    pass_state: _TrainingPassState, routes: Sequence[CampaignRoute]
) -> tuple[int, list[str], bool]:
    executed = 0
    skipped: list[str] = []
    for route in routes:
        if pass_state.runtime.stopped():
            return executed, skipped, True
        delta, was_skipped, stopped_now = _run_training_pass1_route(pass_state, route)
        executed += delta
        if was_skipped:
            skipped.append(f"{STAGE_TRAIN_B16K}:{route.route_id}")
        if stopped_now:
            return executed, skipped, True
    return executed, skipped, False


def _run_training_pass2_route(
    pass_state: _TrainingPassState, route: CampaignRoute, record: JsonObject
) -> tuple[int, bool]:
    rt = pass_state.runtime
    resolved_store = rt.store.root.resolve(strict=True)
    if route.route_id not in pass_state.resolved_plans:
        resolved, setup_error, interrupted = _resolve_training_input_guarded(
            pass_state, route, attempt_number=2
        )
        if interrupted:
            record_operator_interruption(rt.handle, STAGE_TRAIN_B16K, route.route_id, 2)
            return 0, True
        if setup_error is not None:
            record_attempt_result(
                rt.handle,
                STAGE_TRAIN_B16K,
                route.route_id,
                AttemptOutcome(attempt_number=2, attempt_record=setup_error, retry_trigger=None),
                bundle_roots=(rt.root, resolved_store),
            )
            return 1, rt.stopped()
        assert resolved is not None
        if resolved.skip_entry is not None:
            _record_training_skip(pass_state, route, resolved, attempt_number=2)
            is_clause_4b = resolved.skip_entry.get("status") == NOT_ATTEMPTED_AT_THIS_SIZE
            return (0 if is_clause_4b else 1), rt.stopped()
        assert resolved.plan_path is not None and resolved.plan_sha is not None
        pass_state.resolved_plans[route.route_id] = (
            resolved.index_sha,
            resolved.plan_path,
            resolved.plan_sha,
        )
    index_sha, plan_path, plan_sha = pass_state.resolved_plans[route.route_id]
    executor = _bind_training_executor(pass_state, plan_sha)
    expected_plan = expected_point_plan_id(STAGE_TRAIN_B16K, route)
    run_request_id = mark_attempt_running(
        rt.handle, (STAGE_TRAIN_B16K, route.route_id, 2), (expected_plan, plan_sha)
    )
    second_entry, interrupted_run = _run_training_attempt_guarded(
        route, (plan_path, 2, run_request_id), pass_state.config.tuning_store, executor
    )
    if interrupted_run or second_entry is None:
        record_operator_interruption(rt.handle, STAGE_TRAIN_B16K, route.route_id, 2)
        return 0, True
    first = record.get("attempt_1")
    if isinstance(first, dict) and "forward_comparison" in first:
        second_entry["forward_comparison"] = first["forward_comparison"]
    record_attempt_result(
        rt.handle,
        STAGE_TRAIN_B16K,
        route.route_id,
        AttemptOutcome(attempt_number=2, attempt_record=second_entry, retry_trigger=None),
        bundle_roots=(rt.root, resolved_store),
    )
    pass_state.stop_states.append(
        (index_sha, build_route_stop_state(route.route_id, record, plan_sha))
    )
    return 1, rt.stopped()


def _run_training_pass2(
    pass_state: _TrainingPassState, routes: Sequence[CampaignRoute]
) -> tuple[int, bool]:
    rt = pass_state.runtime
    executed = 0
    for route in routes:
        if rt.stopped():
            return executed, True
        record = get_or_create_route_record(rt.handle.state, STAGE_TRAIN_B16K, route.route_id)
        if needs_pass2_retry(record) is None:
            continue
        delta, stopped_now = _run_training_pass2_route(pass_state, route, record)
        executed += delta
        if stopped_now:
            return executed, True
    return executed, False


def run_training_stage(
    runtime: StageRuntime,
    routes: Sequence[CampaignRoute],
    config: TrainingStageConfig,
    *,
    hooks: TrainingStageHooks | None = None,
) -> TrainingStageResult:
    """Run training stage with cached plans, Clause 4b skips, setup isolation, and Clause 9."""
    active_hooks = hooks or TrainingStageHooks()
    pass_state = _TrainingPassState(
        runtime=runtime,
        config=config,
        prepare_fn=active_hooks.prepare_plans or prepare_training_plans,
        execute_hook=active_hooks.execute_plan,
    )
    stage_obj = require_object(
        require_object(runtime.handle.state["stages"], "stages")[STAGE_TRAIN_B16K],
        STAGE_TRAIN_B16K,
    )
    prior_invocations = require_integer(
        stage_obj.get("invocations", 0), 0, 1_000_000, "training invocations"
    )
    started_utc, started_ns = utc_now(), time.perf_counter_ns()
    pass1_exec, skipped, stopped_now = _run_training_pass1(pass_state, routes)
    pass2_exec = 0
    if not stopped_now:
        pass2_exec, stopped_now = _run_training_pass2(pass_state, routes)
    executed = pass1_exec + pass2_exec
    run_id, run_id_created = ensure_stage_run_id(stage_obj, STAGE_TRAIN_B16K)
    if run_id_created:
        save_campaign_state(runtime.handle.path, runtime.handle.state)
    if pass_state.stop_states:
        persist_training_route_stops(runtime, run_id, pass_state.stop_states)
    if executed > 0:
        stage_obj["invocations"] = prior_invocations + 1
        save_campaign_state(runtime.handle.path, runtime.handle.state)
    resolved_store = runtime.store.root.resolve(strict=True)
    existing_summary = resolved_store / TRAINING_SUMMARY_FILENAME
    if (
        executed == 0
        and not pass_state.stop_states
        and summary_matches_journal(stage_obj, existing_summary)
    ):
        summary_path: Path | None = existing_summary
    else:
        single_invocation = prior_invocations == 0 and executed > 0 and not stopped_now
        summary_path = write_training_stage_summary(
            resolved_store,
            runtime.handle.state,
            run_id,
            (started_utc, started_ns, single_invocation, executed),
        )
        if summary_path is not None:
            save_campaign_state(runtime.handle.path, runtime.handle.state)
    return TrainingStageResult(
        summary_path=summary_path,
        executed_attempts=executed,
        skipped_finished=tuple(skipped),
        stopped_by_operator=stopped_now,
    )


__all__ = [
    "TRAINING_SUMMARY_FILENAME",
    "TRAIN_POINT_ID",
    "TrainingAttemptExecutor",
    "TrainingPlanPrepFn",
    "TrainingStageConfig",
    "TrainingStageHooks",
    "TrainingStageResult",
    "build_failed_training_entry_from_attempt",
    "build_training_entry_from_attempt",
    "run_training_stage",
    "training_tuning_env",
]
