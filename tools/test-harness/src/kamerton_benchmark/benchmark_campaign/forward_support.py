"""Support helpers for forward stages: plan execution, adoption, Batch-1 bootstrap, summaries."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from ..forward_session.plan_preparation import PreparationOptions, prepare_session_plan
from ..forward_session.runtime_observation import ObservationOptions, observe_session_runtime
from ..jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
    require_string,
)
from ..learning.route_discovery import resolve_gpu_device_path
from ..route_runner import tuning
from ..route_runner.retries import route_failure_details, route_retry_trigger
from ..route_runner.runner import _read_report_summary, _run_reference_check
from ..route_runner.tuning import (
    AttemptDispatchBinding,
    TuningFillRequest,
    route_workload_key,
    run_tuning_fill,
    scoped_tuning_environment,
    summarize_choice_source,
)
from ..storage.store import FileStore
from .selection import CampaignRoute
from .stage_common import (
    format_bundle_path,
    resolve_bundle_dir,
)

BATCH1_PROFILE = Path("benchmarks/profiles/network-2-batch1.json")
BATCH16K_PROFILE = Path("benchmarks/profiles/network-2-batch16384.json")
BATCH1_SUMMARY_FILENAME = "routes-summary-batch1.json"
BATCH16K_SUMMARY_FILENAME = "routes-summary-batch16384.json"
NO_ANSWER_CODE = "BENCH_REFERENCE_NO_EVIDENCE"
NO_ANSWER_REASON = "no_reference_answer_for_this_plan"

type ForwardAttemptExecutor = Callable[[CampaignRoute, int], JsonObject]
type AnswerBootstrapFn = Callable[[Path, Path, Path, str | None], JsonObject]


@dataclass(frozen=True, slots=True)
class ForwardStageConfig:
    """Configuration for one forward workload stage (batch 1 or batch 16384)."""

    stage_id: str
    workload_profile: Path
    summary_filename: str
    lock_path: Path
    tuning_store: Path
    gpu_device_path: Path | None = None
    sysfs_drm_root: Path = Path("/sys/class/drm")


@dataclass(frozen=True, slots=True)
class ForwardStageHooks:
    """Optional injectable hooks for deterministic offline tests."""

    execute_attempt: ForwardAttemptExecutor | None = None
    compute_answers: AnswerBootstrapFn | None = None


@dataclass(frozen=True, slots=True)
class ForwardStageResult:
    """Outcome summary of one forward stage pass."""

    stage_id: str
    summary_path: Path | None
    executed_attempts: int
    skipped_finished: tuple[str, ...]
    stopped_by_operator: bool = False


def classify_forward_retry(root: Path, resolved_store: Path, entry: JsonObject) -> str | None:
    """Return the Clause 9 retry trigger for a completed forward attempt, or None."""
    raw_bundle = entry.get("result_bundle")
    bundle_dir = resolve_bundle_dir(
        root, resolved_store, raw_bundle if isinstance(raw_bundle, str) else None
    )
    normalized: JsonObject = (
        {**entry, "result_bundle": str(bundle_dir)} if bundle_dir is not None else entry
    )
    return route_retry_trigger(root, normalized)


def route_entry(
    route: CampaignRoute,
    *,
    status: str,
    state_directory: str,
    tuning_fill_status: str,
    details: JsonObject,
) -> JsonObject:
    """Assemble one canonical forward route entry matching routes-summary schema."""
    desc = route.descriptor
    entry: JsonObject = {
        "route_id": route.route_id,
        "engine_id": desc.engine_id,
        "backend_id": desc.backend_id,
        "device": desc.device,
        "status": status,
        "state_directory": state_directory,
        "tuning_roots": list(route.tuning_roots),
        "reads_tuning_phase": route.reads_tuning_phase,
        "tuning_fill_status": tuning_fill_status,
    }
    if "choice_source" in details:
        for key in ("choice_source", "tuning_applied", "launch_choice_sources"):
            entry[key] = details[key]
    for key in ("result_bundle", "median_ns", "reference_check", "error_code", "error_message"):
        entry[key] = details.get(key)
    for key in ("job_id", "attempt_id", "reason"):
        if isinstance(details.get(key), str):
            entry[key] = details[key]
    for key in ("exit_status", "wall_duration_ns"):
        if type(details.get(key)) is int:
            entry[key] = details[key]
    if details.get("has_valid_failed_report") is True:
        entry["has_valid_failed_report"] = True
    return entry


def _build_forward_entry(
    roots: tuple[Path, FileStore],
    route: CampaignRoute,
    terminal_attempt: JsonObject,
    tuning_store: Path | None,
    *,
    allow_existing_check: bool,
) -> JsonObject:
    root, store = roots
    resolved_store = store.root.resolve(strict=True)
    bundles = require_array(terminal_attempt["result_bundles"], "result bundles")
    if not bundles:
        raise BenchmarkError("BENCH_RESULTS_EMPTY", "measured run produced no bundle")
    bundle_rel = require_string(bundles[0], "result bundle")
    bundle_path = store.root / bundle_rel
    state_dir, bundle_text = format_bundle_path(root, resolved_store, bundle_rel)
    measured_store = tuning_store if route.tuning_roots else None
    median_ns, report_reason = _read_report_summary(bundle_path)
    details: JsonObject = {
        "job_id": terminal_attempt.get("job_id"),
        "attempt_id": terminal_attempt.get("attempt_id"),
        "result_bundle": bundle_text,
        "median_ns": median_ns,
        **({"reason": report_reason} if report_reason is not None else {}),
        **summarize_choice_source(
            bundle_path, route.tuning_roots, measured_store, xla=route.reads_tuning_phase
        ),
    }
    check_summary, refusal = _run_reference_check(
        root, store, bundle_path, allow_identical_replay=allow_existing_check
    )
    details["reference_check"] = check_summary
    status = "succeeded"
    if refusal is not None:
        details["error_code"] = refusal.code
        details["error_message"] = str(refusal)
        status = "failed"
    raw_wall = terminal_attempt.get("scheduler_wall_duration_ns")
    details["wall_duration_ns"] = raw_wall if type(raw_wall) is int and raw_wall > 0 else 1
    return route_entry(
        route,
        status=status,
        state_directory=state_dir,
        tuning_fill_status="not_applicable" if not route.tuning_roots else "completed",
        details=details,
    )


def build_forward_entry_from_bundle(
    root: Path,
    store: FileStore,
    route: CampaignRoute,
    terminal_attempt: JsonObject,
    tuning_store: Path | None,
) -> JsonObject:
    """Build a canonical forward entry from a completed succeeded FileStore attempt."""
    return _build_forward_entry(
        (root, store), route, terminal_attempt, tuning_store, allow_existing_check=False
    )


def adopt_forward_entry_from_bundle(
    root: Path,
    store: FileStore,
    route: CampaignRoute,
    terminal_attempt: JsonObject,
    tuning_store: Path | None,
) -> JsonObject:
    """Adopt a succeeded FileStore attempt, reusing a byte-identical retained check on replay."""
    return _build_forward_entry(
        (root, store), route, terminal_attempt, tuning_store, allow_existing_check=True
    )


def build_failed_forward_entry_from_attempt(
    root: Path,
    store: FileStore,
    route: CampaignRoute,
    terminal_attempt: JsonObject,
) -> JsonObject:
    """Build a canonical failed forward entry when adopting a terminal failed FileStore attempt."""
    resolved_store = store.root.resolve(strict=True)
    state_dir = (
        resolved_store.relative_to(root).as_posix()
        if resolved_store.is_relative_to(root)
        else str(resolved_store)
    )
    bundle_text: str | None = None
    raw_bundles = terminal_attempt.get("result_bundles")
    if isinstance(raw_bundles, list) and raw_bundles and isinstance(raw_bundles[0], str):
        state_dir, bundle_text = format_bundle_path(root, resolved_store, raw_bundles[0])
    has_valid_failed_report = terminal_attempt.get("has_valid_failed_report") is True
    raw_wall = terminal_attempt.get("scheduler_wall_duration_ns")
    details: JsonObject = {
        "job_id": terminal_attempt.get("job_id"),
        "attempt_id": terminal_attempt.get("attempt_id"),
        "result_bundle": bundle_text,
        "error_code": terminal_attempt.get("error_code") or "BENCH_ENGINE_FAILED",
        "error_message": terminal_attempt.get("error_message")
        or str(terminal_attempt.get("error_code") or "attempt failed"),
        "wall_duration_ns": raw_wall if type(raw_wall) is int and raw_wall > 0 else 1,
        **(
            {"exit_status": terminal_attempt["exit_status"]}
            if type(terminal_attempt.get("exit_status")) is int
            else {}
        ),
        **({"has_valid_failed_report": True} if has_valid_failed_report else {}),
    }
    return route_entry(
        route,
        status="failed",
        state_directory=state_dir,
        tuning_fill_status="not_applicable" if not route.tuning_roots else "completed",
        details=details,
    )


def _prepare_forward_plans(
    root: Path, store: FileStore, config: ForwardStageConfig, route: CampaignRoute
) -> tuple[Path, Path]:
    gpu_path: Path | None = None
    if route.target == "gpu":
        resolved_gpu = resolve_gpu_device_path(
            route.descriptor.requested_execution,
            route=route.route_row,
            explicit_gpu_path=config.gpu_device_path,
            sysfs_drm_root=config.sysfs_drm_root,
        )
        gpu_path = None if resolved_gpu is None else Path(resolved_gpu)
    runtime_obs_path: Path | None = None
    if route.uses_runtime:
        observed = observe_session_runtime(
            root,
            route.descriptor.template_path,
            config.lock_path,
            options=ObservationOptions(gpu_device_path=gpu_path),
        )
        obs_ref = require_object(observed["runtime_observation"], "runtime observation")
        runtime_obs_path = Path(require_string(obs_ref["path"], "runtime observation path"))
    prepared = prepare_session_plan(
        root,
        route.descriptor.template_path,
        config.lock_path,
        store,
        options=PreparationOptions(
            gpu_device_path=gpu_path,
            runtime_observation=runtime_obs_path,
            workload_profile=config.workload_profile,
        ),
    )
    correctness_plan = Path(
        require_string(
            require_object(prepared["correctness_plan"], "correctness plan")["path"],
            "correctness plan path",
        )
    )
    timed_plan = Path(require_string(require_object(prepared["plan"], "plan")["path"], "plan path"))
    return correctness_plan, timed_plan


def execute_forward_attempt_default(
    root: Path,
    store: FileStore,
    config: ForwardStageConfig,
    route: CampaignRoute,
    *,
    dispatch: AttemptDispatchBinding | None = None,
) -> JsonObject:
    """Execute one forward route directly in FileStore with child-store tuning fill."""
    started_ns = time.perf_counter_ns()
    resolved_store = store.root.resolve(strict=True)
    state_dir = (
        resolved_store.relative_to(root).as_posix()
        if resolved_store.is_relative_to(root)
        else str(resolved_store)
    )
    fill_status = "not_applicable" if not route.tuning_roots else "not_run"
    try:
        correctness_plan, timed_plan = _prepare_forward_plans(root, store, config, route)
        if route.tuning_roots:
            fill_parent_dir = store.create_directory(Path("tuning-fills"))
            with closing(store.child_store(fill_parent_dir)) as fill_parent:
                fill_status = run_tuning_fill(
                    root,
                    fill_parent,
                    TuningFillRequest(
                        route_id=route.route_id,
                        tuning_roots=route.tuning_roots,
                        reads_tuning_phase=route.reads_tuning_phase,
                        correctness_plan=correctness_plan,
                        store_path=config.tuning_store,
                        mode="auto",
                        workload_key=route_workload_key(
                            root, route.descriptor.template_path, config.workload_profile
                        ),
                        fill_environment=route.fill_environment,
                    ),
                )
        measured_store = config.tuning_store if route.tuning_roots else None
        measured_phase = "replay" if route.reads_tuning_phase else None
        with scoped_tuning_environment(measured_store, measured_phase):
            attempt = tuning.execute_plan_in_store(
                root, store, timed_plan, retry_when_busy=False, dispatch=dispatch
            )
        entry = build_forward_entry_from_bundle(root, store, route, attempt, config.tuning_store)
        entry["tuning_fill_status"] = fill_status
        entry["wall_duration_ns"] = max(1, time.perf_counter_ns() - started_ns)
        return entry
    except (BenchmarkError, OSError, ValueError) as error:
        if isinstance(error, BenchmarkError) and error.code == "BENCH_CANCELLED":
            return route_entry(
                route,
                status="interrupted",
                state_directory=state_dir,
                tuning_fill_status=fill_status,
                details={"error_code": "BENCH_CANCELLED", "error_message": str(error)},
            )
        return route_entry(
            route,
            status="failed",
            state_directory=state_dir,
            tuning_fill_status=fill_status,
            details=route_failure_details(error, max(1, time.perf_counter_ns() - started_ns)),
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
    "adopt_forward_entry_from_bundle",
    "build_failed_forward_entry_from_attempt",
    "build_forward_entry_from_bundle",
    "classify_forward_retry",
    "execute_forward_attempt_default",
    "route_entry",
]
