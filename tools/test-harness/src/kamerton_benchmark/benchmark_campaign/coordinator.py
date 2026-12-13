"""Top-level coordinator for `./kamerton bench run-benchmark`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..hardware_limits.campaign_probe_build import CommandRunner
from ..hardware_limits.campaign_probe_exec import operator_stop_flag
from ..hardware_limits.campaign_probes import (
    CampaignProbeHooks,
    CampaignProbeOptions,
    CampaignProbeOutcome,
    GpuMemoryProbeOutcome,
    retry_failed_probes,
    run_or_resume_campaign_probes,
    run_or_reuse_gpu_memory_probe,
)
from ..jsonio import BenchmarkError, JsonObject, JsonValue
from ..storage.store import FileStore
from .export_stage import CampaignExportContext, run_campaign_exports
from .forward_stage import (
    BATCH1_PROFILE,
    BATCH1_SUMMARY_FILENAME,
    BATCH16K_PROFILE,
    BATCH16K_SUMMARY_FILENAME,
    ForwardStageConfig,
    ForwardStageHooks,
    run_forward_stage,
)
from .recovery import campaign_coordinator_lock, make_adoption_handler, recover_running_state
from .selection import (
    CampaignOptions,
    CampaignRoute,
    select_campaign_routes,
    validate_campaign_options,
)
from .stage_common import (
    count_probe_attempts,
    project_stage_points,
    verify_cached_stage_bundles,
)
from .state import (
    CAMPAIGN_STATE_FILENAME,
    STAGE_FORWARD_B1,
    STAGE_FORWARD_B16K,
    STAGE_ORDER,
    STAGE_TRAIN_B16K,
    CampaignStateHandle,
    StageRuntime,
    load_or_init_campaign_state,
    require_source_binding,
    save_campaign_state,
)
from .training_stage import (
    TrainingStageConfig,
    TrainingStageHooks,
    run_training_stage,
)


@dataclass(frozen=True, slots=True)
class CampaignHooks:
    """Injectable external hooks for deterministic offline tests."""

    probe_hooks: CampaignProbeHooks | None = None
    gpu_memory_runner: CommandRunner | None = None
    forward_hooks: ForwardStageHooks | None = None
    training_hooks: TrainingStageHooks | None = None


def _maybe_retry_failed_probes(
    canonical_root: Path,
    resolved_store: Path,
    handle: CampaignStateHandle,
    probe_outcome: CampaignProbeOutcome,
    retry_inputs: tuple[CampaignProbeOptions, CampaignProbeHooks | None],
) -> tuple[CampaignProbeOutcome, bool]:
    if not probe_outcome.failed_rungs:
        return probe_outcome, False
    probe_options, probe_hooks = retry_inputs
    updated = retry_failed_probes(canonical_root, resolved_store, probe_options, hooks=probe_hooks)
    handle.state["probe_selection_path"] = (
        str(updated.selection_path) if updated.selection_path is not None else None
    )
    save_campaign_state(handle.path, handle.state)
    return updated, updated.stopped_by_operator


def _run_large_and_training_stages(
    runtime: StageRuntime,
    selected_routes: tuple[CampaignRoute, ...],
    options: CampaignOptions,
    tuning_store: Path,
    hooks: CampaignHooks,
) -> tuple[int, list[JsonValue], Path | None, Path | None, bool]:
    if runtime.handle.state.get("batch1_canary_verified") is not True:
        raise BenchmarkError(
            "BENCH_BATCH1_CANARY",
            "refusing to run batch-16384 forward or training without verified batch-1 canary",
        )
    executed = 0
    skipped: list[JsonValue] = []
    b16k_res = run_forward_stage(
        runtime,
        selected_routes,
        ForwardStageConfig(
            stage_id=STAGE_FORWARD_B16K,
            workload_profile=BATCH16K_PROFILE,
            summary_filename=BATCH16K_SUMMARY_FILENAME,
            lock_path=options.lock_path,
            tuning_store=tuning_store,
            gpu_device_path=options.gpu_device_path,
            sysfs_drm_root=options.sysfs_drm_root,
        ),
        hooks=hooks.forward_hooks,
    )
    executed += b16k_res.executed_attempts
    skipped.extend(b16k_res.skipped_finished)
    if b16k_res.stopped_by_operator:
        return executed, skipped, b16k_res.summary_path, None, True

    train_res = run_training_stage(
        runtime,
        selected_routes,
        TrainingStageConfig(
            lock_path=options.lock_path,
            tuning_store=tuning_store,
            forward_b16k_summary=b16k_res.summary_path,
            gpu_device_path=options.gpu_device_path,
            sysfs_drm_root=options.sysfs_drm_root,
        ),
        hooks=hooks.training_hooks,
    )
    executed += train_res.executed_attempts
    skipped.extend(train_res.skipped_finished)
    return (
        executed,
        skipped,
        b16k_res.summary_path,
        train_res.summary_path,
        train_res.stopped_by_operator,
    )


@dataclass(slots=True)
class _CampaignExecutionSummary:
    selected_routes: tuple[CampaignRoute, ...]
    selected_devices: frozenset[Literal["cpu", "gpu"]]
    gpu_mem: GpuMemoryProbeOutcome
    summaries: dict[str, JsonValue]
    executed_attempts: int
    executed_probe_attempts: int
    skipped_finished: list[JsonValue]
    adopted_points: list[str]
    interrupted_points: list[str]
    stopped_by_operator: bool
    exports: JsonObject | None = None


def _run_gpu_and_b1(
    runtime: StageRuntime,
    selected_routes: tuple[CampaignRoute, ...],
    selected_devices: frozenset[Literal["cpu", "gpu"]],
    controls: tuple[CampaignOptions, Path, CampaignHooks],
) -> tuple[GpuMemoryProbeOutcome, int, list[JsonValue], Path | None, bool]:
    options, tuning_store, active_hooks = controls
    resolved_store = runtime.store.root.resolve(strict=True)
    gpu_mem = run_or_reuse_gpu_memory_probe(
        runtime.root,
        resolved_store,
        selected_devices,
        command_runner=active_hooks.gpu_memory_runner,
    )
    if gpu_mem.receipt_path is not None:
        runtime.handle.state["gpu_memory_probe_path"] = str(gpu_mem.receipt_path)
    save_campaign_state(runtime.handle.path, runtime.handle.state)
    if runtime.stopped():
        return gpu_mem, 0, [], None, True
    b1_res = run_forward_stage(
        runtime,
        selected_routes,
        ForwardStageConfig(
            stage_id=STAGE_FORWARD_B1,
            workload_profile=BATCH1_PROFILE,
            summary_filename=BATCH1_SUMMARY_FILENAME,
            lock_path=options.lock_path,
            tuning_store=tuning_store,
            gpu_device_path=options.gpu_device_path,
            sysfs_drm_root=options.sysfs_drm_root,
        ),
        hooks=active_hooks.forward_hooks,
    )
    return (
        gpu_mem,
        b1_res.executed_attempts,
        list(b1_res.skipped_finished),
        b1_res.summary_path,
        b1_res.stopped_by_operator,
    )


def _format_campaign_result(
    handle: CampaignStateHandle,
    summary: _CampaignExecutionSummary,
) -> JsonObject:
    state = handle.state
    return {
        "kind": "run_benchmark",
        "source_commit": state["source_commit"],
        "source_tree": state["source_tree"],
        "plan_fingerprint": state["plan_fingerprint"],
        "selected_routes": [route.route_id for route in summary.selected_routes],
        "selected_devices": [str(dev) for dev in sorted(summary.selected_devices)],
        "probe_selection_path": state["probe_selection_path"],
        "executed_probe_attempts": summary.executed_probe_attempts,
        "gpu_memory_probe": {
            "status": summary.gpu_mem.status,
            "reused": summary.gpu_mem.reused,
            "receipt_path": (
                str(summary.gpu_mem.receipt_path)
                if summary.gpu_mem.receipt_path is not None
                else None
            ),
            "exit_code": summary.gpu_mem.exit_code,
            "reason": summary.gpu_mem.reason,
        },
        "summaries": summary.summaries,
        "points": project_stage_points(state["stages"], STAGE_ORDER),
        "executed_attempts": summary.executed_attempts,
        "skipped_finished_points": summary.skipped_finished,
        "adopted_running_points": list(summary.adopted_points),
        "interrupted_restarted_points": list(summary.interrupted_points),
        "stopped_by_operator": summary.stopped_by_operator,
        "state_path": str(handle.path),
        "exports": summary.exports,
    }


def _build_probe_options(
    options: CampaignOptions, selected_devices: frozenset[Literal["cpu", "gpu"]]
) -> CampaignProbeOptions:
    return CampaignProbeOptions(
        selected_devices=selected_devices,
        common_lock=options.lock_path,
        gpu_lock=options.gpu_lock,
        gpu_device_path=options.gpu_device_path,
        blas_library=options.blas_library,
        sys_root=options.sys_root,
    )


def _run_workloads_and_probe_retries(
    runtime: StageRuntime,
    selection: tuple[tuple[CampaignRoute, ...], frozenset[Literal["cpu", "gpu"]]],
    controls: tuple[CampaignOptions, Path, CampaignHooks],
    probe_state: tuple[CampaignProbeOutcome, CampaignProbeOptions],
) -> tuple[
    GpuMemoryProbeOutcome,
    CampaignProbeOutcome,
    int,
    list[JsonValue],
    dict[str, JsonValue],
    bool,
]:
    selected_routes, selected_devices = selection
    options, tuning_store, active_hooks = controls
    probe_outcome, probe_options = probe_state
    resolved_store = runtime.store.root.resolve(strict=True)
    summaries: dict[str, JsonValue] = {
        STAGE_FORWARD_B1: None,
        STAGE_FORWARD_B16K: None,
        STAGE_TRAIN_B16K: None,
    }
    gpu_mem, executed, skipped, b1_path, stopped = _run_gpu_and_b1(
        runtime, selected_routes, selected_devices, controls
    )
    summaries[STAGE_FORWARD_B1] = str(b1_path) if b1_path is not None else None
    if stopped:
        return gpu_mem, probe_outcome, executed, skipped, summaries, True
    # Midpoint failed-probe retry opportunity 1 (after forward_b1, before large forward/training).
    probe_outcome, stopped = _maybe_retry_failed_probes(
        runtime.root,
        resolved_store,
        runtime.handle,
        probe_outcome,
        (probe_options, active_hooks.probe_hooks),
    )
    if stopped or runtime.stopped():
        return gpu_mem, probe_outcome, executed, skipped, summaries, True
    extra_exec, extra_skipped, b16k_path, train_path, stopped = _run_large_and_training_stages(
        runtime, selected_routes, options, tuning_store, active_hooks
    )
    executed += extra_exec
    skipped.extend(extra_skipped)
    summaries[STAGE_FORWARD_B16K] = str(b16k_path) if b16k_path is not None else None
    summaries[STAGE_TRAIN_B16K] = str(train_path) if train_path is not None else None
    if stopped or runtime.stopped():
        return gpu_mem, probe_outcome, executed, skipped, summaries, True
    # End-of-campaign failed-probe retry opportunity 2 (exhausts max_retries=2 within one run).
    probe_outcome, stopped = _maybe_retry_failed_probes(
        runtime.root,
        resolved_store,
        runtime.handle,
        probe_outcome,
        (probe_options, active_hooks.probe_hooks),
    )
    return gpu_mem, probe_outcome, executed, skipped, summaries, stopped


def _execute_campaign_phases(
    canonical_root: Path,
    store: FileStore,
    handle: CampaignStateHandle,
    selection: tuple[tuple[CampaignRoute, ...], frozenset[Literal["cpu", "gpu"]]],
    execution: tuple[CampaignOptions, Path, CampaignHooks],
) -> tuple[GpuMemoryProbeOutcome, int, int, list[JsonValue], dict[str, JsonValue], bool]:
    _selected_routes, selected_devices = selection
    options, _tuning_store, active_hooks = execution
    resolved_store = store.root.resolve(strict=True)
    state = handle.state
    probe_options = _build_probe_options(options, selected_devices)
    raw_sel_path = state.get("probe_selection_path")
    probe_before_path = (
        Path(raw_sel_path).parent / "probes-state.json"
        if isinstance(raw_sel_path, str)
        else resolved_store / "hardware-limits/probes-state.json"
    )
    probe_attempts_before = count_probe_attempts(probe_before_path)
    probe_outcome = run_or_resume_campaign_probes(
        canonical_root, resolved_store, probe_options, hooks=active_hooks.probe_hooks
    )
    state["probe_selection_path"] = (
        str(probe_outcome.selection_path) if probe_outcome.selection_path is not None else None
    )
    if probe_outcome.stopped_by_operator:
        save_campaign_state(handle.path, state)
        gpu_mem = GpuMemoryProbeOutcome(
            status="not_applicable",
            reused=False,
            receipt_path=None,
            source_commit=probe_outcome.source_commit,
        )
        summaries: dict[str, JsonValue] = {
            STAGE_FORWARD_B1: None,
            STAGE_FORWARD_B16K: None,
            STAGE_TRAIN_B16K: None,
        }
        probe_delta = max(0, count_probe_attempts(probe_outcome.state_path) - probe_attempts_before)
        return gpu_mem, 0, probe_delta, [], summaries, True

    with operator_stop_flag() as stopped:
        runtime = StageRuntime(root=canonical_root, store=store, handle=handle, stopped=stopped)
        gpu_mem, probe_outcome, executed, skipped, summaries, stopped_now = (
            _run_workloads_and_probe_retries(
                runtime, selection, execution, (probe_outcome, probe_options)
            )
        )
    probe_delta = max(0, count_probe_attempts(probe_outcome.state_path) - probe_attempts_before)
    return gpu_mem, executed, probe_delta, skipped, summaries, stopped_now


def run_benchmark_campaign(
    root: Path,
    store: FileStore,
    options: CampaignOptions,
    *,
    hooks: CampaignHooks | None = None,
) -> JsonObject:
    """Run or resume the benchmark campaign: probes, b1, midpoint retry, b16k, train, end retry."""
    canonical_root = root.resolve(strict=True)
    validate_campaign_options(canonical_root, options)
    require_source_binding(canonical_root)
    selected_routes, selected_devices = select_campaign_routes(
        canonical_root, device=options.device, routes=options.routes
    )
    all_routes, _all_devices = select_campaign_routes(canonical_root)
    resolved_store = store.root.resolve(strict=True)
    state_path = resolved_store / CAMPAIGN_STATE_FILENAME
    tuning_store = resolved_store / "tuning"
    active_hooks = hooks or CampaignHooks()

    with campaign_coordinator_lock(resolved_store):
        handle, _resumed = load_or_init_campaign_state(canonical_root, state_path)
        all_routes_by_id = {route.route_id: route for route in all_routes}
        adopted_points, interrupted_points = recover_running_state(
            store,
            handle,
            all_routes_by_id,
            adopt_fn=make_adoption_handler(canonical_root, store, all_routes_by_id, tuning_store),
        )
        verify_cached_stage_bundles(canonical_root, resolved_store, handle.state, STAGE_ORDER)
        gpu_mem, executed, probe_delta, skipped, summaries, stopped = _execute_campaign_phases(
            canonical_root,
            store,
            handle,
            (selected_routes, selected_devices),
            (options, tuning_store, active_hooks),
        )
        exports = (
            run_campaign_exports(
                CampaignExportContext(
                    root=canonical_root,
                    store=store,
                    handle=handle,
                    selected_routes=selected_routes,
                    options=options,
                    summaries=summaries,
                )
            )
            if options.output_directory is not None and not stopped
            else None
        )
    return _format_campaign_result(
        handle,
        _CampaignExecutionSummary(
            selected_routes=selected_routes,
            selected_devices=selected_devices,
            gpu_mem=gpu_mem,
            summaries=summaries,
            executed_attempts=executed,
            executed_probe_attempts=probe_delta,
            skipped_finished=skipped,
            adopted_points=adopted_points,
            interrupted_points=interrupted_points,
            stopped_by_operator=stopped,
            exports=exports,
        ),
    )


__all__ = [
    "CampaignHooks",
    "CampaignOptions",
    "run_benchmark_campaign",
]
