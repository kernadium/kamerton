"""Per-command GPU authority scoping for integrated language and coverage verification."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from kamerton_build import gpu_authority, gpu_routing, gpu_slots, process_environment
from kamerton_build.gpu_authority import GpuPlan, Job, Lease
from kamerton_build.registry import BuildError, Registry

from . import fail_fast as _fail_fast
from . import machine_concurrency, resource_classification
from .test_reuse.approved import approved_duplicate_tests

if TYPE_CHECKING:
    from .execution_resources import StreamRoute
    from .gate_execution import GateRow

# Non-duplicate COV-001 commands mapped to the registered component(s) whose GPU-free marks
# govern whether they may run without holding the GPU lock. Unlisted commands fail closed (WHOLE).
_COVERAGE_COMMAND_OWNERS: Mapping[str, tuple[str, ...]] = {
    "integrity_check_tests": ("quality_tools",),
    "integrity_mutate_checkers": ("quality_tools",),
    "coverage_census": ("quality_tools",),
    "coverage_verify": ("quality_tools",),
    "python_coverage_erase": ("quality_tools",),
    "python_canonical_suite_coverage_json": ("quality_tools",),
    "python_coverage_json": ("quality_tools",),
    "python_harness_coverage_run": ("smoke_harness",),
    "dotnet_restore_locked": ("dotnet_educational", "dotnet_optimized"),
    "dotnet_build_release": ("dotnet_educational", "dotnet_optimized"),
}

_CONFIG_EXIT_CODE = 2
_SIGINT_EXIT_CODE = 130
_PLAN: ContextVar[GpuPlan | None] = ContextVar("kamerton_integrated_gpu_plan", default=None)
_LEASE: ContextVar[Lease | None] = ContextVar("kamerton_integrated_gpu_lease", default=None)
_COVERAGE_SCOPES: ContextVar[Mapping[str, str] | None] = ContextVar(
    "kamerton_integrated_coverage_scopes", default=None
)


def active_plan() -> GpuPlan | None:
    """Return the active integrated GPU authority plan, or None when the authority is off."""
    return _PLAN.get()


def _active_lease() -> Lease | None:
    """Return the held GPU lease for the command running in this context, if any."""
    return _LEASE.get()


def _component_is_proven_free(plan: GpuPlan, component_id: str) -> bool:
    gates = [
        gate_scopes for (owner, _gate), gate_scopes in plan.scopes.items() if owner == component_id
    ]
    return bool(gates) and all(
        scope == gpu_authority.FREE for gate_scopes in gates for scope in gate_scopes.values()
    )


def derive_coverage_scopes(root: Path, plan: GpuPlan) -> dict[str, str]:
    """Derive per-coverage-command authority scopes directly from the registry and COV-001."""
    scopes: dict[str, str] = {}
    registry = Registry.load(root)
    by_id = {row["component_id"]: row for row in registry.components}
    for (component_id, test_index), coverage_id in approved_duplicate_tests(root).items():
        row = by_id.get(component_id)
        test_cmds = row["gates"].get("test", ()) if row is not None else ()
        if 0 <= test_index < len(test_cmds):
            argv = tuple(test_cmds[test_index])
            scopes[coverage_id] = plan.scopes.get((component_id, "test"), {}).get(
                argv, gpu_authority.WHOLE
            )
    for command_id, owners in _COVERAGE_COMMAND_OWNERS.items():
        if all(_component_is_proven_free(plan, owner) for owner in owners):
            scopes[command_id] = gpu_authority.FREE
    return scopes


def plan_from_environment(
    root: Path,
    *,
    time_limit_seconds: float | None = None,
    priority: int | None = None,
) -> GpuPlan | None:
    """Build the integrated per-command GPU plan from KAMERTON_GPU_AUTHORITY, or None when off."""
    authority = gpu_authority.from_environment(time_limit_seconds, priority)
    if authority is None:
        return None
    gpu_authority.refuse_inherited_holder(authority.lock_path)
    authority.require_lock_file()
    registry = Registry.load(root)
    rows = registry.rows_with_shared(registry.select(None, None))
    return gpu_routing.gpu_plan(rows, "check", None, authority)


@contextmanager
def using_plan(
    plan: GpuPlan | None, *, coverage_scopes: Mapping[str, str] | None = None
) -> Iterator[None]:
    """Bind an integrated GPU plan (and derived coverage scopes) for one verification run."""
    plan_token = _PLAN.set(plan)
    scopes_token = _COVERAGE_SCOPES.set(None if coverage_scopes is None else dict(coverage_scopes))
    try:
        yield
    finally:
        _COVERAGE_SCOPES.reset(scopes_token)
        _PLAN.reset(plan_token)


@contextmanager
def integrated_run(root: Path, *, fail_fast: bool = False) -> Iterator[GpuPlan | None]:
    """Build or inherit the integrated GPU plan, bind coverage scopes, and install stop handling."""
    gpu_plan = active_plan() or plan_from_environment(root)
    existing_scopes = _COVERAGE_SCOPES.get()
    coverage_scopes = (
        existing_scopes
        if existing_scopes is not None or gpu_plan is None
        else derive_coverage_scopes(root, gpu_plan)
    )
    coordinator = (
        machine_concurrency.active_coordinator()
        or machine_concurrency.default_coordinator(
            None if gpu_plan is None else gpu_plan.authority.lock_path
        )
    )
    if gpu_plan is not None:
        gpu_authority.INTERRUPTED.clear()
    with (
        _fail_fast.ending_commands_on_interrupt(
            fail_fast or gpu_plan is not None,
            on_interrupt=gpu_authority.INTERRUPTED.set if gpu_plan is not None else None,
        ),
        using_plan(gpu_plan, coverage_scopes=coverage_scopes),
        machine_concurrency.using_coordinator(coordinator),
    ):
        yield gpu_plan


def coverage_job(
    command: Mapping[str, object],
    *,
    coverage_scopes: Mapping[str, str] | None = None,
) -> Job:
    """Classify one coverage command fail-closed from derived registry scopes and GPU resources."""
    command_id = str(command.get("id", ""))
    raw_argv = command.get("argv")
    argv: tuple[str, ...] = (
        tuple(str(token) for token in raw_argv)
        if isinstance(raw_argv, Sequence) and not isinstance(raw_argv, (str, bytes))
        else ()
    )
    uses_gpu = "gpu" in resource_classification.coverage_resources(command)
    active_scopes = (_COVERAGE_SCOPES.get() or {}) if coverage_scopes is None else coverage_scopes
    derived = active_scopes.get(command_id, gpu_authority.WHOLE)
    if uses_gpu:
        scope = gpu_authority.DECLARED
    elif derived == gpu_authority.FREE:
        scope = gpu_authority.FREE
    else:
        scope = gpu_authority.WHOLE
    exclusive = scope != gpu_authority.FREE and gpu_slots.is_gpu_timing_command(
        command_id, "test", argv
    )
    return Job(
        scope, f"coverage:{command_id}", gpu_authority.command_text(argv), exclusive=exclusive
    )


@dataclass(frozen=True, slots=True)
class _JobControl:
    exclusive: bool = False
    cancel: threading.Event | None = None
    job_override: Job | None = None
    on_lease: Callable[[Lease], None] | None = None


def _run_job[ResultT](
    plan: GpuPlan,
    job: Job,
    invoke: Callable[[], ResultT],
    exit_status: Callable[[ResultT], int | None],
    control: _JobControl,
) -> ResultT:
    active_job = control.job_override or job
    if control.cancel is not None and control.cancel.is_set():
        raise gpu_authority.GpuWaitCancelledError("Cancelled before the command started.")
    if active_job.scope == gpu_authority.FREE:
        with machine_concurrency.acquire_active(exclusive=control.exclusive, cancel=control.cancel):
            return invoke()
    if control.exclusive:
        raise BuildError(
            f"timing-exclusive command {active_job.label} must not require the GPU lock",
            _CONFIG_EXIT_CODE,
        )

    # Three-phase non-blocking handshake: never hold gpu.lock waiting for lane/memory,
    # nor hold lane/memory waiting for gpu.lock.
    def with_gpu_lock(inner: Callable[[], ResultT]) -> ResultT:
        with plan.authority.held(active_job, cancel=control.cancel) as lease:
            if gpu_authority.INTERRUPTED.is_set():
                raise BuildError("Interrupted before the command started.", _SIGINT_EXIT_CODE)
            if control.cancel is not None and control.cancel.is_set():
                raise gpu_authority.GpuWaitCancelledError("Cancelled before the command started.")
            token = _LEASE.set(lease)
            try:
                result = inner()
            finally:
                _LEASE.reset(token)
            lease.exit_status = exit_status(result)
        if control.on_lease is not None:
            control.on_lease(lease)
        return result

    coordinator = machine_concurrency.active_coordinator()
    if coordinator is None:
        return with_gpu_lock(invoke)
    return coordinator.run_under_gpu_lock(with_gpu_lock, invoke, cancel=control.cancel)


def run_gate_row(
    row: GateRow,
    invoke: Callable[[], int],
    *,
    cancel: threading.Event | None = None,
    job_override: Job | None = None,
    on_lease: Callable[[Lease], None] | None = None,
) -> int:
    """Run one registered gate row under the active integrated GPU authority, if enabled."""
    exclusive = resource_classification.is_timing_exclusive_gate(
        row.component.component_id, row.gate, row.argv
    )
    plan = active_plan()
    if plan is None:
        with machine_concurrency.acquire_active(exclusive=exclusive, cancel=cancel):
            return invoke()
    job = plan.job(row.component.component_id, row.gate, row.index, row.argv)
    return _run_job(
        plan,
        job,
        invoke,
        lambda code: code,
        _JobControl(exclusive, cancel, job_override, on_lease),
    )


def run_gate_row_with_recovery(
    row: GateRow,
    invoke: Callable[[Path], int],
    judge: Callable[[int, Path], int],
    *,
    log_stem: Path,
    cancel: threading.Event | None = None,
) -> tuple[int, dict[str, object]]:
    """Run one gate row, performing one exclusive solo rerun on shared overlap failure."""
    leases: list[Lease] = []
    observed = judge(
        run_gate_row(row, lambda: invoke(log_stem), cancel=cancel, on_lease=leases.append),
        log_stem,
    )
    cancelled = bool(gpu_authority.INTERRUPTED.is_set() or (cancel is not None and cancel.is_set()))
    if not leases or not gpu_slots.should_rerun_solo(
        leases[-1].mode,
        overlapped=leases[-1].overlapped,
        observed_exit=observed,
        cancelled=cancelled,
    ):
        return observed, {"observed_exit": observed}
    plan = active_plan()
    if plan is None:
        raise RuntimeError("GPU overlap recovery requires an active GPU plan")
    solo_stem = log_stem.with_name(f"{log_stem.name}.solo")
    solo_job = gpu_routing.solo_rerun_job(
        plan.job(row.component.component_id, row.gate, row.index, row.argv)
    )
    solo_exit = judge(
        run_gate_row(row, lambda: invoke(solo_stem), cancel=cancel, job_override=solo_job),
        solo_stem,
    )
    return solo_exit, gpu_routing.overlap_rerun_observation(
        first_exit=observed, solo_exit=solo_exit, first_log=log_stem, solo_log=solo_stem
    )


def run_coverage_command(
    command: Mapping[str, object],
    invoke: Callable[[], tuple[tuple[str, ...], int]],
    *,
    cancel: threading.Event | None = None,
) -> tuple[tuple[str, ...], int]:
    """Run one coverage command under the active integrated GPU authority, if enabled."""
    exclusive = resource_classification.is_timing_exclusive_coverage(command)
    plan = active_plan()
    if plan is None:
        with machine_concurrency.acquire_active(exclusive=exclusive, cancel=cancel):
            return invoke()
    return _run_job(
        plan,
        coverage_job(command),
        invoke,
        lambda result: result[1],
        _JobControl(exclusive, cancel),
    )


def apply_to_launch(
    argv: Sequence[str],
    env: Mapping[str, str],
    route: StreamRoute,
    *,
    cwd: Path | None = None,
) -> tuple[Sequence[str], Mapping[str, str], StreamRoute]:
    """Strip authority vars, hide devices whenever no lease is held, and attach any active lease."""
    if active_plan() is None:
        return argv, env, route
    child_env = {
        name: value
        for name, value in env.items()
        if name not in process_environment.GPU_AUTHORITY_VARIABLES
    }
    lease = _active_lease()
    if lease is None:
        child_env.update(gpu_authority.HIDDEN_DEVICES)
        child_argv = process_environment.preserve_device_visibility(list(argv), child_env)
        return child_argv, child_env, route
    child_env.update(
        process_environment.slot_cache_environment(child_env, slot=lease.slot, root=cwd)
    )
    descriptors = tuple(dict.fromkeys((*lease.descriptors, *route.inherited_descriptors)))
    limit = (
        lease.time_limit_seconds
        if route.time_limit_seconds is None
        else min(route.time_limit_seconds, lease.time_limit_seconds)
    )
    updated_route = replace(
        route,
        time_limit_seconds=limit,
        inherited_descriptors=descriptors,
        supervised=True,
    )
    return argv, child_env, updated_route
