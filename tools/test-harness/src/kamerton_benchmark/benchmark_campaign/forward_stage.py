"""Forward workload stages (batch 1 + batch 16384) with Batch-1 canary gate and Clause 9."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object
from ..route_runner.tuning import AttemptDispatchBinding
from .forward_bootstrap import (
    BoundForwardExecutor,
    authoritative_forward_summary_entry,
    default_compute_answers,
    is_cold_missing_answer_entry,
    maybe_bootstrap_batch1,
    require_batch1_canary_verified,
    write_forward_stage_summary,
)
from .forward_support import (
    BATCH1_PROFILE,
    BATCH1_SUMMARY_FILENAME,
    BATCH16K_PROFILE,
    BATCH16K_SUMMARY_FILENAME,
    NO_ANSWER_CODE,
    NO_ANSWER_REASON,
    AnswerBootstrapFn,
    ForwardAttemptExecutor,
    ForwardStageConfig,
    ForwardStageHooks,
    ForwardStageResult,
    build_failed_forward_entry_from_attempt,
    build_forward_entry_from_bundle,
    classify_forward_retry,
    execute_forward_attempt_default,
)
from .recovery import expected_point_plan_id
from .selection import CampaignRoute
from .stage_common import ensure_stage_run_id, summary_matches_journal, utc_now
from .state import (
    CANARY_ANSWER_NEEDED,
    CANARY_RECHECK_NEEDED,
    STAGE_FORWARD_B1,
    AttemptOutcome,
    StageRuntime,
    bind_running_attempt,
    get_or_create_route_record,
    is_pass1_complete,
    mark_attempt_running,
    needs_pass2_retry,
    record_attempt_result,
    record_canary_bootstrap_pending,
    record_operator_interruption,
    save_campaign_state,
    stage_routes,
)


@dataclass(frozen=True, slots=True)
class _ForwardPassEnv:
    runtime: StageRuntime
    config: ForwardStageConfig
    executor: BoundForwardExecutor
    compute_fn: AnswerBootstrapFn


def _make_bound_forward_executor(
    runtime: StageRuntime,
    config: ForwardStageConfig,
    hook: ForwardAttemptExecutor | None,
) -> BoundForwardExecutor:
    if hook is not None:
        return lambda route, attempt_number, _req_id: hook(route, attempt_number)

    def _execute(route: CampaignRoute, _attempt_number: int, run_request_id: str) -> JsonObject:
        dispatch = AttemptDispatchBinding(
            run_request_id=run_request_id,
            on_attempt_started=lambda job_id, att_id, plan_id, plan_sha: bind_running_attempt(
                runtime.handle,
                (config.stage_id, route.route_id),
                (job_id, att_id, plan_id, plan_sha),
            ),
        )
        return execute_forward_attempt_default(
            runtime.root, runtime.store, config, route, dispatch=dispatch
        )

    return _execute


def _run_forward_attempt_guarded(
    executor: BoundForwardExecutor, route: CampaignRoute, attempt_number: int, run_request_id: str
) -> tuple[JsonObject | None, bool]:
    try:
        entry = executor(route, attempt_number, run_request_id)
    except KeyboardInterrupt:
        return None, True
    if entry.get("status") == "interrupted":
        return None, True
    return entry, False


def _enforce_prior_batch1_canary_if_recorded(runtime: StageRuntime) -> None:
    if runtime.handle.state.get("batch1_canary_verified") is True:
        return
    canary_id = runtime.handle.state.get("batch1_canary_route_id")
    if not isinstance(canary_id, str) or not canary_id:
        return
    raw_rec = stage_routes(runtime.handle.state, STAGE_FORWARD_B1).get(canary_id)
    if not isinstance(raw_rec, dict):
        return
    if raw_rec.get("status") in {CANARY_ANSWER_NEEDED, CANARY_RECHECK_NEEDED}:
        return
    entry = authoritative_forward_summary_entry(require_object(raw_rec, canary_id))
    if entry is None:
        return
    resolved_store = runtime.store.root.resolve(strict=True)
    if (
        runtime.handle.state.get("batch1_canary_recheck_done") is not True
        and is_cold_missing_answer_entry(runtime.root, resolved_store, entry) is not None
    ):
        return
    require_batch1_canary_verified(runtime.handle, canary_id, entry)


def _finish_canary_bootstrap(
    env: _ForwardPassEnv, route: CampaignRoute, initial_entry: JsonObject
) -> tuple[int, bool, bool]:
    rt = env.runtime
    resolved_store = rt.store.root.resolve(strict=True)
    rechecked, extra = maybe_bootstrap_batch1(
        rt.root,
        rt.store,
        rt.handle,
        (route, initial_entry),
        (env.executor, env.compute_fn, rt.stopped),
    )
    if rechecked.get("status") == "interrupted":
        record_operator_interruption(rt.handle, STAGE_FORWARD_B1, route.route_id, 1)
        return extra, False, True
    trigger = classify_forward_retry(rt.root, resolved_store, rechecked)
    record_attempt_result(
        rt.handle,
        STAGE_FORWARD_B1,
        route.route_id,
        AttemptOutcome(attempt_number=1, attempt_record=rechecked, retry_trigger=trigger),
        bundle_roots=(rt.root, resolved_store),
    )
    require_batch1_canary_verified(rt.handle, route.route_id, rechecked)
    return extra, False, rt.stopped()


def _reuse_pass1_route(
    env: _ForwardPassEnv, route: CampaignRoute, record: JsonObject, *, needs_canary: bool
) -> tuple[int, bool, bool] | None:
    rt = env.runtime
    resolved_store = rt.store.root.resolve(strict=True)
    if needs_canary and record.get("status") in {CANARY_ANSWER_NEEDED, CANARY_RECHECK_NEEDED}:
        initial = record.get("canary_bootstrap_entry")
        if isinstance(initial, dict):
            return _finish_canary_bootstrap(env, route, initial)
    if not is_pass1_complete(record):
        return None
    if needs_canary:
        auth = authoritative_forward_summary_entry(record)
        if auth is not None:
            if (
                rt.handle.state.get("batch1_canary_recheck_done") is not True
                and is_cold_missing_answer_entry(rt.root, resolved_store, auth) is not None
            ):
                record_canary_bootstrap_pending(
                    rt.handle, route.route_id, auth, bundle_roots=(rt.root, resolved_store)
                )
                return _finish_canary_bootstrap(env, route, auth)
            require_batch1_canary_verified(rt.handle, route.route_id, auth)
    return 0, record.get("final_outcome") is not None, False


def _run_one_pass1_route(env: _ForwardPassEnv, route: CampaignRoute) -> tuple[int, bool, bool]:
    """Execute or reuse one route in Pass 1; return (executed_delta, skipped_finished, stopped)."""
    rt = env.runtime
    resolved_store = rt.store.root.resolve(strict=True)
    record = get_or_create_route_record(rt.handle.state, env.config.stage_id, route.route_id)
    needs_canary = (
        env.config.stage_id == STAGE_FORWARD_B1
        and rt.handle.state.get("batch1_canary_verified") is not True
    )
    reused = _reuse_pass1_route(env, route, record, needs_canary=needs_canary)
    if reused is not None:
        return reused
    expected_plan = expected_point_plan_id(env.config.stage_id, route)
    run_request_id = mark_attempt_running(
        rt.handle, (env.config.stage_id, route.route_id, 1), (expected_plan, None)
    )
    entry, interrupted = _run_forward_attempt_guarded(env.executor, route, 1, run_request_id)
    if interrupted or entry is None:
        record_operator_interruption(rt.handle, env.config.stage_id, route.route_id, 1)
        return 0, False, True
    if (
        needs_canary
        and rt.handle.state.get("batch1_canary_recheck_done") is not True
        and is_cold_missing_answer_entry(rt.root, resolved_store, entry) is not None
    ):
        record_canary_bootstrap_pending(
            rt.handle, route.route_id, entry, bundle_roots=(rt.root, resolved_store)
        )
        if rt.stopped():
            return 1, False, True
        extra, was_skipped, stopped_now = _finish_canary_bootstrap(env, route, entry)
        return 1 + extra, was_skipped, stopped_now
    trigger = classify_forward_retry(rt.root, resolved_store, entry)
    record_attempt_result(
        rt.handle,
        env.config.stage_id,
        route.route_id,
        AttemptOutcome(attempt_number=1, attempt_record=entry, retry_trigger=trigger),
        bundle_roots=(rt.root, resolved_store),
    )
    if needs_canary:
        require_batch1_canary_verified(rt.handle, route.route_id, entry)
    return 1, False, rt.stopped()


def _pending_batch1_canary_id(runtime: StageRuntime) -> str | None:
    if runtime.handle.state.get("batch1_canary_verified") is True:
        return None
    canary_id = runtime.handle.state.get("batch1_canary_route_id")
    if isinstance(canary_id, str) and canary_id:
        return canary_id
    for route_id, raw_rec in sorted(stage_routes(runtime.handle.state, STAGE_FORWARD_B1).items()):
        if isinstance(raw_rec, dict) and raw_rec.get("status") in {
            CANARY_ANSWER_NEEDED,
            CANARY_RECHECK_NEEDED,
        }:
            return route_id
    return None


def _order_batch1_routes_with_pending_canary(
    runtime: StageRuntime, routes: Sequence[CampaignRoute]
) -> tuple[CampaignRoute, ...]:
    canary_id = _pending_batch1_canary_id(runtime)
    if canary_id is None:
        return tuple(routes)
    matching = [route for route in routes if route.route_id == canary_id]
    if not matching:
        raise BenchmarkError(
            "BENCH_BATCH1_CANARY",
            f"pending batch-1 canary {canary_id!r} must complete before running other routes",
        )
    others = [route for route in routes if route.route_id != canary_id]
    return (matching[0], *others)


def _run_forward_pass1(
    env: _ForwardPassEnv, routes: Sequence[CampaignRoute]
) -> tuple[int, list[str], bool]:
    rt = env.runtime
    ordered_routes: Sequence[CampaignRoute] = routes
    if env.config.stage_id == STAGE_FORWARD_B1:
        _enforce_prior_batch1_canary_if_recorded(rt)
        ordered_routes = _order_batch1_routes_with_pending_canary(rt, routes)
    executed = 0
    skipped: list[str] = []
    for route in ordered_routes:
        if rt.stopped():
            return executed, skipped, True
        delta, was_skipped, stopped_now = _run_one_pass1_route(env, route)
        executed += delta
        if was_skipped:
            skipped.append(f"{env.config.stage_id}:{route.route_id}")
        if stopped_now:
            return executed, skipped, True
    return executed, skipped, False


def _run_forward_pass2(env: _ForwardPassEnv, routes: Sequence[CampaignRoute]) -> tuple[int, bool]:
    rt = env.runtime
    executed = 0
    for route in routes:
        if rt.stopped():
            return executed, True
        record = get_or_create_route_record(rt.handle.state, env.config.stage_id, route.route_id)
        if needs_pass2_retry(record) is None:
            continue
        expected_plan = expected_point_plan_id(env.config.stage_id, route)
        run_request_id = mark_attempt_running(
            rt.handle, (env.config.stage_id, route.route_id, 2), (expected_plan, None)
        )
        second_entry, interrupted = _run_forward_attempt_guarded(
            env.executor, route, 2, run_request_id
        )
        if interrupted or second_entry is None:
            record_operator_interruption(rt.handle, env.config.stage_id, route.route_id, 2)
            return executed, True
        executed += 1
        record_attempt_result(
            rt.handle,
            env.config.stage_id,
            route.route_id,
            AttemptOutcome(attempt_number=2, attempt_record=second_entry, retry_trigger=None),
            bundle_roots=(rt.root, rt.store.root.resolve(strict=True)),
        )
        if rt.stopped():
            return executed, True
    return executed, False


def run_forward_stage(
    runtime: StageRuntime,
    routes: Sequence[CampaignRoute],
    config: ForwardStageConfig,
    *,
    hooks: ForwardStageHooks | None = None,
) -> ForwardStageResult:
    """Run one forward stage with durable resume, Batch-1 canary gate, stop safety, and Clause 9."""
    active_hooks = hooks or ForwardStageHooks()
    env = _ForwardPassEnv(
        runtime=runtime,
        config=config,
        executor=_make_bound_forward_executor(runtime, config, active_hooks.execute_attempt),
        compute_fn=active_hooks.compute_answers or default_compute_answers,
    )
    stage_obj = require_object(
        require_object(runtime.handle.state["stages"], "stages")[config.stage_id], config.stage_id
    )
    prior_invocations = require_integer(
        stage_obj.get("invocations", 0), 0, 1_000_000, "stage invocations"
    )
    started_utc, started_ns = utc_now(), time.perf_counter_ns()
    pass1_exec, skipped, stopped_now = _run_forward_pass1(env, routes)
    pass2_exec = 0
    if not stopped_now:
        pass2_exec, stopped_now = _run_forward_pass2(env, routes)
    executed = pass1_exec + pass2_exec
    _run_id, run_id_created = ensure_stage_run_id(stage_obj, config.stage_id)
    if executed > 0:
        stage_obj["invocations"] = prior_invocations + 1
    if executed > 0 or run_id_created:
        save_campaign_state(runtime.handle.path, runtime.handle.state)
    resolved_store = runtime.store.root.resolve(strict=True)
    existing_summary = resolved_store / config.summary_filename
    if executed == 0 and summary_matches_journal(stage_obj, existing_summary):
        summary_path: Path | None = existing_summary
    else:
        single_invocation = prior_invocations == 0 and executed > 0 and not stopped_now
        summary_path = write_forward_stage_summary(
            runtime.root,
            resolved_store,
            runtime.handle.state,
            config,
            (started_utc, started_ns, single_invocation, executed),
        )
        if summary_path is not None:
            save_campaign_state(runtime.handle.path, runtime.handle.state)
    return ForwardStageResult(
        stage_id=config.stage_id,
        summary_path=summary_path,
        executed_attempts=executed,
        skipped_finished=tuple(skipped),
        stopped_by_operator=stopped_now,
    )


__all__ = [
    "BATCH1_PROFILE",
    "BATCH1_SUMMARY_FILENAME",
    "BATCH16K_PROFILE",
    "BATCH16K_SUMMARY_FILENAME",
    "NO_ANSWER_CODE",
    "NO_ANSWER_REASON",
    "AnswerBootstrapFn",
    "ForwardAttemptExecutor",
    "ForwardStageConfig",
    "ForwardStageHooks",
    "ForwardStageResult",
    "build_failed_forward_entry_from_attempt",
    "build_forward_entry_from_bundle",
    "classify_forward_retry",
    "run_forward_stage",
]
