"""Library-reference probe orchestration, durable resume/retry, and selection output."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from ..jsonio import BenchmarkError, JsonObject, require_integer, require_object
from ..machine.exclusive_gpu import scoped_gpu_lease_stop
from .acquisition import Acquisition, acquire_native_probe
from .campaign_gpu_memory_probe import (
    GPU_MEMORY_PROBE_TIMEOUT_SECONDS,
    GpuMemoryProbeOutcome,
    run_or_reuse_gpu_memory_probe,
)
from .campaign_probe_build import (
    CPU_ACQUIRE_BUILD_DIR,
    ROCM_ACQUIRE_BUILD_DIR,
    ROCM_TOOLCHAIN_RELATIVE_PATH,
    CommandRunner,
    CpuRuntimeVerifier,
    DeviceTarget,
    ProbeBuildHooks,
    ProbeBuildResult,
    ensure_probe_binaries,
)
from .campaign_probe_exec import (
    AcquireFn,
    ProbeRunEnv,
    execute_one_rung,
    operator_stop_flag,
    reconcile_running_rungs,
)
from .campaign_probe_setup import (
    COPY_BYTES,
    CPU_LADDER,
    GPU_FORMATS,
    GPU_LADDER,
    CampaignProbeOptions,
    ProbeRungSpec,
    bind_rung_executables,
    expectations_from_device_plans,
    plan_selected_rungs,
)
from .campaign_probe_state import (
    PROBES_STATE_FILENAME,
    VerifyRungFn,
    atomic_write_canonical_json,
    load_or_init_probe_state,
    reconcile_device_plans,
    require_git_head_commit,
    resolve_probe_workspace,
    verify_all_cached_succeeded_rungs,
    write_campaign_selection,
)
from .host_discovery import DEFAULT_BLAS_LIBRARY_PATHS
from .receipts import load_acquired_rung


@dataclass(frozen=True, slots=True)
class CampaignProbeHooks:
    """Injectable external dependencies for deterministic offline tests."""

    command_runner: CommandRunner | None = None
    acquire_fn: AcquireFn | None = None
    verify_rung_fn: VerifyRungFn | None = None
    blas_search_paths: tuple[Path, ...] = DEFAULT_BLAS_LIBRARY_PATHS
    gnu_cxx_compiler: Path | None = None
    cpu_runtime_verifier: CpuRuntimeVerifier | None = None


@dataclass(frozen=True, slots=True)
class CampaignProbeOutcome:
    """Summary of one campaign probe orchestration or retry pass."""

    probe_workspace: Path
    state_path: Path
    selection_path: Path | None
    source_commit: str
    builds: dict[str, ProbeBuildResult]
    succeeded_rungs: tuple[str, ...]
    failed_rungs: tuple[str, ...]
    reused_rungs: tuple[str, ...]
    interrupted_recovered_rungs: tuple[str, ...]
    unavailable_devices: dict[str, str]
    adopted_rungs: tuple[str, ...] = ()
    interrupted_rungs: tuple[str, ...] = ()
    stopped_by_operator: bool = False


@dataclass(slots=True)
class _PassTracking:
    reused: list[str]
    adopted: list[str]
    interrupted_recovered: list[str]
    interrupted_now: list[str]
    unavailable: dict[str, str]
    stopped_by_operator: bool = False


def _default_acquire(plan: Acquisition, gpu_lock: Path | None) -> JsonObject:
    return acquire_native_probe(plan, gpu_lock=gpu_lock)


def _select_rungs_for_pass(
    state: JsonObject,
    planned: list[ProbeRungSpec],
    *,
    retry_mode: bool,
    max_retries: int,
) -> list[tuple[ProbeRungSpec, bool]]:
    rungs = require_object(state["rungs"], "rungs")
    selected: list[tuple[ProbeRungSpec, bool]] = []
    for spec in planned:
        existing = (
            require_object(rungs[spec.rung_id], spec.rung_id) if spec.rung_id in rungs else None
        )
        status = existing.get("status") if existing is not None else None
        if status == "succeeded":
            continue
        if status == "interrupted" and existing is not None:
            selected.append((spec, existing.get("pending_is_retry") is True))
            continue
        if retry_mode:
            if existing is None or status != "failed":
                continue
            retries = require_integer(existing.get("retry_count", 0), 0, 1_000_000, "retry_count")
            if retries < max_retries:
                selected.append((spec, True))
        elif status != "failed":
            selected.append((spec, False))
    return selected


def _record_device_availability(
    state: JsonObject,
    selected_devices: frozenset[DeviceTarget],
    unavailable: dict[str, str],
) -> None:
    devices_map = require_object(state["devices"], "devices")
    for device_key, reason in unavailable.items():
        devices_map[device_key] = {"status": "unavailable", "reason": reason}
    for device_key in ("CPU", "GPU"):
        target = cast(DeviceTarget, device_key.lower())
        if target in selected_devices and device_key not in unavailable:
            devices_map[device_key] = {"status": "available", "reason": None}


def _summarize_outcome(
    env: ProbeRunEnv,
    state: JsonObject,
    builds: dict[str, ProbeBuildResult],
    tracking: _PassTracking,
) -> CampaignProbeOutcome:
    selection_path = write_campaign_selection(env.workspace, state)
    rungs = require_object(state["rungs"], "rungs")
    succeeded = tuple(
        sorted(
            rid
            for rid, rec in rungs.items()
            if require_object(rec, rid).get("status") == "succeeded"
        )
    )
    failed = tuple(
        sorted(
            rid for rid, rec in rungs.items() if require_object(rec, rid).get("status") == "failed"
        )
    )
    source_commit = require_object(state, "state")["source_commit"]
    assert isinstance(source_commit, str)
    return CampaignProbeOutcome(
        probe_workspace=env.workspace,
        state_path=env.state_path,
        selection_path=selection_path,
        source_commit=source_commit,
        builds=builds,
        succeeded_rungs=succeeded,
        failed_rungs=failed,
        reused_rungs=tuple(sorted(tracking.reused)),
        interrupted_recovered_rungs=tuple(sorted(tracking.interrupted_recovered)),
        unavailable_devices=tracking.unavailable,
        adopted_rungs=tuple(sorted(tracking.adopted)),
        interrupted_rungs=tuple(sorted(tracking.interrupted_now)),
        stopped_by_operator=tracking.stopped_by_operator,
    )


def _execute_planned_pass(
    env: ProbeRunEnv,
    state: JsonObject,
    pending: list[tuple[ProbeRungSpec, bool]],
    hooks: CampaignProbeHooks,
    tracking: _PassTracking,
) -> dict[str, ProbeBuildResult]:
    devices_needing_build = frozenset(spec.target for spec, _retry in pending)
    retry_by_id = {spec.rung_id: is_retry for spec, is_retry in pending}
    with operator_stop_flag() as stopped, scoped_gpu_lease_stop(stopped):
        pass_env = (
            replace(
                env,
                acquire_fn=lambda plan, gpu_lock: acquire_native_probe(
                    plan, gpu_lock=gpu_lock, stop_requested=stopped
                ),
            )
            if hooks.acquire_fn is None
            else env
        )
        builds = ensure_probe_binaries(
            pass_env.root,
            devices_needing_build,
            parallelism=pass_env.options.build_parallelism,
            hooks=ProbeBuildHooks(
                command_runner=hooks.command_runner,
                gnu_cxx_compiler=hooks.gnu_cxx_compiler,
                cpu_runtime_verifier=hooks.cpu_runtime_verifier,
                stopped=stopped,
            ),
        )
        for target in pass_env.options.selected_devices - devices_needing_build:
            if target.upper() not in tracking.unavailable:
                builds[target] = ProbeBuildResult(target=target, status="reused", executable=None)
        if stopped() or any(res.status == "interrupted" for res in builds.values()):
            tracking.stopped_by_operator = True
            atomic_write_canonical_json(pass_env.state_path, state)
            return builds
        bound_specs, build_failures = bind_rung_executables([spec for spec, _r in pending], builds)
        tracking.unavailable.update(build_failures)
        _record_device_availability(state, pass_env.options.selected_devices, tracking.unavailable)
        atomic_write_canonical_json(pass_env.state_path, state)
        for spec in bound_specs:
            if stopped():
                tracking.stopped_by_operator = True
                break
            outcome = execute_one_rung(
                pass_env, state, spec, is_retry=retry_by_id[spec.rung_id], stopped=stopped
            )
            if outcome == "interrupted":
                tracking.interrupted_now.append(spec.rung_id)
                tracking.stopped_by_operator = True
                break
            if stopped():
                tracking.stopped_by_operator = True
                break
    return builds


def _run_probe_pass(
    root: Path,
    state_root: Path,
    options: CampaignProbeOptions,
    hooks: CampaignProbeHooks,
    *,
    retry_mode: bool,
) -> CampaignProbeOutcome:
    if options.max_retries < 0:
        raise BenchmarkError("BENCH_HARDWARE_LIMIT", "max_retries must be non-negative")
    canonical_root = root.resolve(strict=True)
    source_commit = require_git_head_commit(canonical_root)
    workspace, canonical_state = resolve_probe_workspace(canonical_root, state_root)
    state_path = workspace / PROBES_STATE_FILENAME
    verify_fn = hooks.verify_rung_fn or load_acquired_rung
    acquire_fn = hooks.acquire_fn or _default_acquire
    state = load_or_init_probe_state(
        state_path,
        source_commit=source_commit,
        probe_workspace=workspace,
        canonical_state_root=canonical_state,
    )
    planned, device_plans, unavailable = plan_selected_rungs(
        workspace, options, hooks.blas_search_paths
    )
    reconcile_device_plans(state, device_plans, requested_unavailable=unavailable)
    expectations = expectations_from_device_plans(
        require_object(state["device_plans"], "campaign probe state device_plans")
    )
    for spec in planned:
        expectations[spec.rung_id] = spec.expectation
    reused = verify_all_cached_succeeded_rungs(
        canonical_root, state, expectations=expectations, verify_fn=verify_fn
    )
    adopted, interrupted_recovered = reconcile_running_rungs(
        canonical_root, state, planned, verify_fn
    )
    pending = _select_rungs_for_pass(
        state, planned, retry_mode=retry_mode, max_retries=options.max_retries
    )
    env = ProbeRunEnv(canonical_root, workspace, state_path, options, acquire_fn, verify_fn)
    tracking = _PassTracking(reused, adopted, interrupted_recovered, [], unavailable)
    builds = _execute_planned_pass(env, state, pending, hooks, tracking)
    return _summarize_outcome(env, state, builds, tracking)


def run_or_resume_campaign_probes(
    root: Path,
    state_root: Path,
    options: CampaignProbeOptions,
    *,
    hooks: CampaignProbeHooks | None = None,
) -> CampaignProbeOutcome:
    """Run planned library-reference probe rungs, reusing verified results and recovering stops."""
    return _run_probe_pass(
        root, state_root, options, hooks or CampaignProbeHooks(), retry_mode=False
    )


def retry_failed_probes(
    root: Path,
    state_root: Path,
    options: CampaignProbeOptions,
    *,
    hooks: CampaignProbeHooks | None = None,
) -> CampaignProbeOutcome:
    """Retry previously failed probe rungs up to options.max_retries and refresh selection.json."""
    return _run_probe_pass(
        root, state_root, options, hooks or CampaignProbeHooks(), retry_mode=True
    )


__all__ = [
    "COPY_BYTES",
    "CPU_ACQUIRE_BUILD_DIR",
    "CPU_LADDER",
    "GPU_FORMATS",
    "GPU_LADDER",
    "GPU_MEMORY_PROBE_TIMEOUT_SECONDS",
    "ROCM_ACQUIRE_BUILD_DIR",
    "ROCM_TOOLCHAIN_RELATIVE_PATH",
    "AcquireFn",
    "CampaignProbeHooks",
    "CampaignProbeOptions",
    "CampaignProbeOutcome",
    "CommandRunner",
    "CpuRuntimeVerifier",
    "DeviceTarget",
    "GpuMemoryProbeOutcome",
    "ProbeBuildHooks",
    "ProbeBuildResult",
    "ProbeRungSpec",
    "ensure_probe_binaries",
    "retry_failed_probes",
    "run_or_resume_campaign_probes",
    "run_or_reuse_gpu_memory_probe",
]
