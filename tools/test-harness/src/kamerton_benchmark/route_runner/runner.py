"""Run every registered forward-session route from one command with tuning-store handling.

Each selected route executes in its own isolated child store below the caller's state root,
observing runtime identity when required, preparing its plan, filling cold tuning stores on
the untimed correctness plan (never the measured plan), running the measured session, and
recording the forward reference check. One failing route never prevents later routes from
running; all outcomes are persisted to routes-summary.json before returning or failing closed.
"""

from __future__ import annotations

import importlib
import os
import time
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from ..comparison.timing_routes import discover_timing_routes
from ..forward_session.plan_preparation import PreparationOptions, prepare_session_plan
from ..forward_session.runtime_observation import observe_session_runtime
from ..forward_session.runtime_routes import runtime_route, uses_runtime
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    load_json,
    require_array,
    require_integer,
    require_object,
    require_string,
)
from ..learning.route_discovery import (
    LearningRouteDescriptor,
    resolve_gpu_device_path,
    select_learning_routes,
)
from ..machine.measurement_fitness import physical_target
from ..measurement.measurement_routes import validate_gpu_path
from ..publication.same_computation import (
    STORE_VARIABLE,
    declared_tuning_fill_environment,
    declared_tuning_roots,
    tuning_store,
)
from ..publication.tuning_phase import reads_tuning_phase
from ..runtime.git_runner import checkout_head_commit
from ..storage.store import FileStore
from . import tuning
from .retries import (
    DeferredRetryLoop,
    persist_route_progress,
    route_failure_details,
    run_deferred_route_retries,
)
from .retries import (
    route_retry_trigger as _route_retry_trigger,
)
from .summary import (
    SUMMARY_FILENAME,
    SUMMARY_SCHEMA,
    SummaryContext,
    build_dry_run_summary,
    failure_message,
    require_clean_summary_target,
    write_output_copy,
)
from .tuning import (
    TuningFillRequest,
    WorkloadFillScope,
    planned_fill_status,
    route_workload_key,
    run_tuning_fill,
    scoped_tuning_environment,
    summarize_choice_source,
    tuning_store_populated,
)

_DEVICE_FILTERS = frozenset({"all", "cpu", "gpu"})
_TUNING_FILL_MODES = frozenset({"auto", "always", "never"})


@dataclass(frozen=True, slots=True)
class RouteRunOptions:
    """Explicit caller options for running one or all registered forward-session routes."""

    lock_path: Path | None = None
    device: str = "all"
    routes: tuple[str, ...] = ()
    workload_profile: Path | None = None
    gpu_device_path: Path | None = None
    tuning_store: Path | None = None
    tuning_fill: str = "auto"
    observe_runtime: bool = True
    run_reference_check: bool = True
    retry_when_busy: bool = False
    deferred_retries: bool = True
    dry_run: bool = False
    fitness_overrides: tuple[str, ...] = ()
    output_path: Path | None = None
    sysfs_drm_root: Path = Path("/sys/class/drm")


@dataclass(frozen=True, slots=True)
class _RoutePlan:
    """Resolved execution and tuning metadata for one registered route."""

    descriptor: LearningRouteDescriptor
    target: str
    uses_runtime: bool
    tuning_roots: tuple[str, ...]
    fill_environment: tuple[tuple[str, str], ...]
    reads_tuning_phase: bool
    route_row: JsonObject | None


def select_routes(
    root: Path, *, device: str = "all", route_selectors: Sequence[str] = ()
) -> tuple[_RoutePlan, ...]:
    """Discover, filter, and annotate registered routes in registry order."""
    if device not in _DEVICE_FILTERS:
        raise BenchmarkError("BENCH_ARGUMENTS", f"unsupported device filter: {device}")
    all_routes = discover_timing_routes(root, route_selectors)
    if route_selectors:
        chosen: list[LearningRouteDescriptor] = []
        seen: set[str] = set()
        for selector in route_selectors:
            for item in select_learning_routes(all_routes, selector):
                if item.route_id not in seen:
                    seen.add(item.route_id)
                    chosen.append(item)
        descriptors = tuple(chosen)
    else:
        descriptors = all_routes
    plans: list[_RoutePlan] = []
    for descriptor in descriptors:
        needs_runtime = uses_runtime(descriptor.engine_id)
        route_row = runtime_route(root, descriptor.requested_execution) if needs_runtime else None
        target = physical_target(descriptor.requested_execution, route_row)
        if device not in {"all", target}:
            continue
        roots = tuple(declared_tuning_roots(root, descriptor.requested_execution))
        fill_env = tuple(
            sorted(declared_tuning_fill_environment(root, descriptor.requested_execution).items())
        )
        plans.append(
            _RoutePlan(
                descriptor=descriptor,
                target=target,
                uses_runtime=needs_runtime,
                tuning_roots=roots,
                fill_environment=fill_env,
                reads_tuning_phase=reads_tuning_phase(descriptor.requested_execution, route_row),
                route_row=route_row,
            )
        )
    if not plans:
        raise BenchmarkError("BENCH_ARGUMENTS", "no registered routes match the requested filter")
    return tuple(plans)


def _resolve_tuning_store(plans: Sequence[_RoutePlan], explicit: Path | None) -> Path | None:
    needs_store = any(plan.tuning_roots for plan in plans)
    if explicit is not None:
        return tuning_store({STORE_VARIABLE: str(explicit)})
    ambient = os.environ.get(STORE_VARIABLE)
    if ambient:
        return tuning_store(os.environ)
    if needs_store:
        return tuning_store({})
    return None


def _validate_options(plans: Sequence[_RoutePlan], options: RouteRunOptions) -> Path | None:
    if options.tuning_fill not in _TUNING_FILL_MODES:
        raise BenchmarkError(
            "BENCH_ARGUMENTS", f"unsupported tuning fill mode: {options.tuning_fill}"
        )
    if options.dry_run and options.output_path is not None:
        raise BenchmarkError("BENCH_ARGUMENTS", "--output cannot be combined with --dry-run")
    if options.lock_path is None:
        if not options.dry_run:
            raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "run-routes requires --lock")
    elif not options.lock_path.is_absolute() or ".." in options.lock_path.parts:
        raise BenchmarkError("BENCH_MEASUREMENT_LOCK", "machine lock must be a clean absolute path")
    gpu_plans = [plan for plan in plans if plan.target == "gpu"]
    if options.gpu_device_path is not None:
        if not gpu_plans:
            raise BenchmarkError(
                "BENCH_FITNESS_DEVICE", "CPU routes must not bind a GPU device path"
            )
        validate_gpu_path(
            gpu_plans[0].descriptor.requested_execution,
            str(options.gpu_device_path),
            route=gpu_plans[0].route_row,
        )
    return _resolve_tuning_store(plans, options.tuning_store)


def _dry_run_projection(
    root: Path,
    plans: Sequence[_RoutePlan],
    options: RouteRunOptions,
    context: SummaryContext,
) -> JsonObject:
    routes: list[JsonObject] = [
        _route_entry(
            plan,
            status="planned",
            state_directory=None,
            tuning_fill_status=planned_fill_status(
                plan.tuning_roots,
                xla=plan.reads_tuning_phase,
                store_path=context.store_path,
                mode=options.tuning_fill,
                scope=WorkloadFillScope(
                    plan.descriptor.route_id,
                    route_workload_key(
                        root, plan.descriptor.template_path, options.workload_profile
                    ),
                ),
            ),
            details={},
        )
        for plan in plans
    ]
    return build_dry_run_summary(context, routes)


def _read_report_summary(bundle: Path) -> tuple[str | None, str | None]:
    report_path = bundle / "report.json"
    if not report_path.is_file():
        return None, None
    report = load_json(report_path, "cell report", canonical=True, document_kind="report")
    raw_reason = report.get("reason")
    reason = raw_reason if isinstance(raw_reason, str) else None
    speed = report.get("inference_speed")
    if not isinstance(speed, dict) or speed.get("status") != "observed":
        return None, reason
    median = speed.get("median_ns")
    return (median if isinstance(median, str) else None), reason


def _run_reference_check(
    root: Path,
    route_store: FileStore,
    bundle: Path,
    *,
    allow_identical_replay: bool = False,
) -> tuple[JsonObject, BenchmarkError | None]:
    check_module = importlib.import_module("..forward_session.reference_check", __package__)
    cli_module = importlib.import_module("..forward_session.reference_cli", __package__)
    record, retained = cast(
        tuple[JsonObject, bool],
        check_module.record_reference_check(
            root, route_store, bundle, allow_identical_replay=allow_identical_replay
        ),
    )
    refusal = cast(
        "BenchmarkError | None", cli_module.reference_check_refusal(check_module, record)
    )
    raw_reason = record["reason"]
    reason = None if raw_reason is None else require_string(raw_reason, "reference check reason")
    summary: JsonObject = {
        "outcome": require_string(record["outcome"], "reference check outcome"),
        "reason": reason,
        "compared_value_count": require_integer(
            record["compared_value_count"], 0, (1 << 62) - 1, "compared value count"
        ),
        "retained": retained,
    }
    return summary, refusal


def _route_entry(
    plan: _RoutePlan,
    *,
    status: str,
    state_directory: str | None,
    tuning_fill_status: str,
    details: JsonObject,
) -> JsonObject:
    return {
        "route_id": plan.descriptor.route_id,
        "engine_id": plan.descriptor.engine_id,
        "backend_id": plan.descriptor.backend_id,
        "device": plan.descriptor.device,
        "status": status,
        "state_directory": state_directory,
        "tuning_roots": list(plan.tuning_roots),
        "reads_tuning_phase": plan.reads_tuning_phase,
        "tuning_fill_status": tuning_fill_status,
        **(
            {
                "choice_source": details["choice_source"],
                "tuning_applied": details["tuning_applied"],
                "launch_choice_sources": details["launch_choice_sources"],
            }
            if "choice_source" in details
            else {}
        ),
        "result_bundle": details.get("result_bundle"),
        "median_ns": details.get("median_ns"),
        **({"reason": details["reason"]} if isinstance(details.get("reason"), str) else {}),
        "reference_check": details.get("reference_check"),
        "error_code": details.get("error_code"),
        "error_message": details.get("error_message"),
        **(
            {"exit_status": details["exit_status"]}
            if details.get("exit_status") is not None
            else {}
        ),
        **(
            {"has_valid_failed_report": True}
            if details.get("has_valid_failed_report") is True
            else {}
        ),
        **(
            {"wall_duration_ns": details["wall_duration_ns"]}
            if type(details.get("wall_duration_ns")) is int
            else {}
        ),
    }


def _resolve_route_inputs(
    root: Path, plan: _RoutePlan, options: RouteRunOptions
) -> tuple[Path | None, Path | None]:
    assert options.lock_path is not None
    gpu_path: Path | None = None
    if plan.target == "gpu":
        resolved = resolve_gpu_device_path(
            plan.descriptor.requested_execution,
            route=plan.route_row,
            explicit_gpu_path=options.gpu_device_path,
            sysfs_drm_root=options.sysfs_drm_root,
        )
        gpu_path = None if resolved is None else Path(resolved)
    runtime_obs_path: Path | None = None
    if plan.uses_runtime and options.observe_runtime:
        observed = observe_session_runtime(
            root,
            plan.descriptor.template_path,
            options.lock_path,
            gpu_device_path=gpu_path,
            fitness_overrides=options.fitness_overrides,
        )
        obs_ref = require_object(observed["runtime_observation"], "runtime observation")
        runtime_obs_path = Path(require_string(obs_ref["path"], "runtime observation path"))
    return gpu_path, runtime_obs_path


@dataclass
class _RouteProgress:
    """Mutable per-route progress preserved if a later execution phase fails."""

    store_path: Path | None
    state_directory: str | None = None
    tuning_fill_status: str = "not_applicable"


def _prepare_and_measure_route(
    root: Path,
    stores: tuple[FileStore, FileStore],
    plan: _RoutePlan,
    options: RouteRunOptions,
    progress: _RouteProgress,
) -> tuple[str, JsonObject]:
    assert options.lock_path is not None
    parent_store, route_store = stores
    gpu_path, runtime_obs_path = _resolve_route_inputs(root, plan, options)
    prepared = prepare_session_plan(
        root,
        plan.descriptor.template_path,
        options.lock_path,
        route_store,
        options=PreparationOptions(
            gpu_device_path=gpu_path,
            runtime_observation=runtime_obs_path,
            workload_profile=options.workload_profile,
            fitness_overrides=options.fitness_overrides,
        ),
    )
    correctness_plan = Path(
        require_string(
            require_object(prepared["correctness_plan"], "correctness plan")["path"],
            "correctness plan path",
        )
    )
    timed_plan = Path(require_string(require_object(prepared["plan"], "plan")["path"], "plan path"))
    if plan.tuning_roots and progress.store_path is not None:
        progress.tuning_fill_status = run_tuning_fill(
            root,
            parent_store,
            TuningFillRequest(
                route_id=plan.descriptor.route_id,
                tuning_roots=plan.tuning_roots,
                reads_tuning_phase=plan.reads_tuning_phase,
                correctness_plan=correctness_plan,
                store_path=progress.store_path,
                mode=options.tuning_fill,
                workload_key=route_workload_key(
                    root, plan.descriptor.template_path, options.workload_profile
                ),
                fill_environment=plan.fill_environment,
            ),
        )
    measured_store = progress.store_path if plan.tuning_roots else None
    measured_phase = "replay" if plan.reads_tuning_phase else None
    with scoped_tuning_environment(measured_store, measured_phase):
        attempt = tuning.execute_plan_in_store(
            root, route_store, timed_plan, retry_when_busy=options.retry_when_busy
        )
    bundles = require_array(attempt["result_bundles"], "result bundles")
    if not bundles:
        raise BenchmarkError("BENCH_RESULTS_EMPTY", "measured run produced no bundle")
    bundle_rel = require_string(bundles[0], "result bundle")
    resolved_route_root = route_store.root.resolve(strict=True)
    bundle_path = route_store.root / bundle_rel
    median_ns, report_reason = _read_report_summary(bundle_path)
    details: JsonObject = {
        "result_bundle": (resolved_route_root / bundle_rel).relative_to(root).as_posix(),
        "median_ns": median_ns,
        **({"reason": report_reason} if report_reason is not None else {}),
        **summarize_choice_source(
            bundle_path, plan.tuning_roots, measured_store, xla=plan.reads_tuning_phase
        ),
    }
    if options.run_reference_check:
        check_summary, refusal = _run_reference_check(root, route_store, bundle_path)
        details["reference_check"] = check_summary
        if refusal is not None:
            details["error_code"] = refusal.code
            details["error_message"] = str(refusal)
            return "failed", details
    return "succeeded", details


@dataclass(frozen=True, slots=True)
class _RouteRunTarget:
    root: Path
    parent_store: FileStore
    store_path: Path | None
    state_name: str | None = None


def _run_one_route(
    target: _RouteRunTarget,
    plan: _RoutePlan,
    options: RouteRunOptions,
) -> JsonObject:
    started_ns = time.perf_counter_ns()
    progress = _RouteProgress(
        store_path=target.store_path,
        tuning_fill_status="not_applicable" if not plan.tuning_roots else "not_run",
    )
    try:
        route_dir = target.parent_store.create_directory(
            Path(target.state_name or plan.descriptor.route_id)
        )
        with closing(target.parent_store.child_store(route_dir)) as route_store:
            progress.state_directory = (
                route_store.root.resolve(strict=True).relative_to(target.root).as_posix()
            )
            status, details = _prepare_and_measure_route(
                target.root, (target.parent_store, route_store), plan, options, progress
            )
        details["wall_duration_ns"] = max(1, time.perf_counter_ns() - started_ns)
        return _route_entry(
            plan,
            status=status,
            state_directory=progress.state_directory,
            tuning_fill_status=progress.tuning_fill_status,
            details=details,
        )
    except (BenchmarkError, OSError, ValueError) as error:
        return _route_entry(
            plan,
            status="failed",
            state_directory=progress.state_directory,
            tuning_fill_status=progress.tuning_fill_status,
            details=route_failure_details(error, max(1, time.perf_counter_ns() - started_ns)),
        )


def run_routes(root: Path, store: FileStore, options: RouteRunOptions) -> JsonObject:
    """Run every selected registered forward-session route and persist a complete summary."""
    resolved_root = root.resolve(strict=True)
    plans = select_routes(resolved_root, device=options.device, route_selectors=options.routes)
    store_path = _validate_options(plans, options)
    if not options.dry_run:
        require_clean_summary_target(store)
    context = SummaryContext(
        device_filter=options.device,
        tuning_fill=options.tuning_fill,
        store_path=store_path,
        workload_profile=options.workload_profile,
        selected_count=len(plans),
        source_commit=checkout_head_commit(resolved_root),
    )
    if options.dry_run:
        return _dry_run_projection(resolved_root, plans, options, context)
    loop = DeferredRetryLoop(
        root=resolved_root,
        store=store,
        context=context,
        output_path=options.output_path,
        run_started_utc=datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        run_started_ns=time.perf_counter_ns(),
    )
    route_results: list[JsonObject] = []
    summary_path, payload, summary, failed_rows = "", b"", cast(JsonObject, {}), list[JsonObject]()
    for plan in plans:
        route_results.append(
            _run_one_route(_RouteRunTarget(resolved_root, store, store_path), plan, options)
        )
        summary, failed_rows, summary_path, payload = persist_route_progress(loop, route_results)
    if options.deferred_retries:
        retried = run_deferred_route_retries(
            loop,
            plans,
            route_results,
            lambda plan: _run_one_route(
                _RouteRunTarget(
                    resolved_root,
                    store,
                    store_path,
                    state_name=f"{plan.descriptor.route_id}-attempt-2",
                ),
                plan,
                options,
            ),
        )
        if retried is not None:
            summary, failed_rows, summary_path, payload = retried
    summary["summary_path"] = summary_path
    summary["output_path"] = write_output_copy(options.output_path, payload)
    if failed_rows:
        raise BenchmarkError(
            "BENCH_RUN_ROUTES_FAILED",
            failure_message(failed_rows, len(route_results), summary_path),
        )
    return summary


_ROUTE_RETRY_TRIGGER_EXPORT = _route_retry_trigger


__all__ = [
    "SUMMARY_FILENAME",
    "SUMMARY_SCHEMA",
    "RouteRunOptions",
    "run_routes",
    "select_routes",
    "tuning_store_populated",
]
