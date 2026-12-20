"""Which registered commands a CPU or GPU route runs, and how each relates to the GPU authority."""

from __future__ import annotations

import argparse
import importlib
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import configure_reuse, gpu_authority
from .registry import BuildError

if TYPE_CHECKING:
    from kamerton_quality.gate_execution import GateRow
    from kamerton_quality.gate_registry import QualityComponent


def require_route(rows: tuple[dict[str, Any], ...], route: str | None) -> None:
    """Every selected row offers the route: its own scope, or a declared split/CPU alternative."""
    for row in rows:
        development = row["development"]
        offered = development["route"]
        split = offered == "mixed" and (
            (bool(development.get("command_routes")) and route in {"cpu", "gpu"})
            or (route == "cpu" and bool(development.get("standalone_cpu_gates")))
        )
        if route and route != offered and not split:
            raise BuildError(
                f"{row['component_id']} registered gates have {offered} scope, not {route}; "
                "use list. Mixed gates without declared command routes cannot be filtered to a "
                "CPU/GPU route.",
                2,
            )


def _routed(
    gates: Mapping[str, Sequence[tuple[str, ...]]],
    development: Mapping[str, Any] | None,
    route: str | None,
) -> dict[str, tuple[tuple[tuple[str, ...], str | None], ...]]:
    """Per gate, each command a route runs with the route its row declares for it (None: none)."""
    standalone = (
        development.get("standalone_cpu_gates")
        if route == "cpu" and development is not None
        else None
    )
    if standalone is not None:
        declared = development.get("command_routes") if development is not None else None
        routed_standalone: dict[str, tuple[tuple[tuple[str, ...], str | None], ...]] = {}
        for gate, commands in gates.items():
            if gate in standalone:
                routed_standalone[gate] = tuple(
                    (tuple(command), "cpu") for command in standalone[gate]
                )
            elif declared is not None and gate in declared:
                kept = tuple(
                    (command, command_route)
                    for command, command_route in zip(commands, declared[gate], strict=True)
                    if command_route in {"cpu", "both", "both_gpu_free"}
                )
                if kept:
                    routed_standalone[gate] = kept
        return routed_standalone
    if route not in {"cpu", "gpu"} or development is None or "command_routes" not in development:
        declared = development.get("command_routes") if development is not None else None
        return {
            gate: tuple(
                (command, None if declared is None else declared[gate][index])
                for index, command in enumerate(commands)
            )
            for gate, commands in gates.items()
        }
    declared = development["command_routes"]
    routed = {
        gate: tuple(
            (command, command_route)
            for command, command_route in zip(commands, declared[gate], strict=True)
            if command_route in {route, "both", "both_gpu_free"}
        )
        for gate, commands in gates.items()
    }
    return {gate: commands for gate, commands in routed.items() if commands}


def routed_gates(
    gates: Mapping[str, Sequence[tuple[str, ...]]],
    development: Mapping[str, Any] | None,
    route: str | None,
) -> dict[str, tuple[tuple[str, ...], ...]]:
    """The gates a route runs: for --route cpu or gpu, a split mixed row keeps the commands declared
    for that route or for both (including explicitly GPU-free shared preparation).

    Without a route, with --route mixed (which only asserts the row's scope), or for a row that is
    not a split mixed row, every command runs. A gate left with no command for the route is dropped.
    """
    return {
        gate: tuple(command for command, _declared in commands)
        for gate, commands in _routed(gates, development, route).items()
    }


def routed_authority_scopes(
    component: str,
    gates: Mapping[str, Sequence[tuple[str, ...]]],
    development: Mapping[str, Any] | None,
    route: str | None,
    *,
    proven_gpu_free: bool = False,
) -> dict[str, dict[tuple[str, ...], str]]:
    """Per gate, how each command routed_gates keeps relates to the GPU authority, by command.

    A command declared CPU or both_gpu_free runs without it. A command declared GPU or both runs
    under it. When the row does not say, the command runs under it unless the row is a CPU engine
    row or a shared component marked proven GPU-free.
    Whatever the routes and marks say, a command the executor already knows as a GPU user
    (resource_classification.gate_resources) always takes it. A command that appears twice with
    different scopes keeps the one that takes the authority.
    """
    resources = importlib.import_module("kamerton_quality.resource_classification")
    proven_free = (development is not None and development.get("proven_gpu_free") is True) or (
        development is None and proven_gpu_free is True
    )
    scopes: dict[str, dict[tuple[str, ...], str]] = {}
    for gate, commands in _routed(gates, development, route).items():
        gate_scopes = scopes.setdefault(gate, {})
        for command, declared in commands:
            uses_gpu = "gpu" in resources.gate_resources(component, gate, command)
            if declared in {"cpu", "both_gpu_free"} or (declared is None and proven_free):
                scope = gpu_authority.WHOLE if uses_gpu else gpu_authority.FREE
            else:
                scope = gpu_authority.WHOLE if declared is None else gpu_authority.DECLARED
            if gate_scopes.get(tuple(command), gpu_authority.FREE) == gpu_authority.FREE:
                gate_scopes[tuple(command)] = scope
    return scopes


def registered_gates(
    gates: Mapping[str, Sequence[tuple[str, ...]]], verb: str
) -> Mapping[str, Sequence[tuple[str, ...]]]:
    """The gates a verb runs, before any route filter."""
    if verb == "check":
        return gates
    return {key: value for key, value in gates.items() if key == verb}


def plan_scopes(
    rows: tuple[dict[str, Any], ...], verb: str, route: str | None
) -> dict[tuple[str, str], dict[tuple[str, ...], str]]:
    """Per component and gate, how each command the rows run relates to the GPU authority."""
    return {
        (row["component_id"], gate): gate_scopes
        for row in rows
        for gate, gate_scopes in routed_authority_scopes(
            row["component_id"],
            registered_gates(row["gates"], verb),
            row.get("development"),
            route,
            proven_gpu_free=row.get("proven_gpu_free") is True,
        ).items()
    }


@dataclass(frozen=True, slots=True)
class GpuCommandFilter:
    """Which registered commands --no-gpu or --gpu-only runs, skips, or hides devices for."""

    no_gpu: bool = False
    gpu_only: bool = False
    scopes: Mapping[tuple[str, str], Mapping[tuple[str, ...], str]] = field(default_factory=dict)
    prerequisites: frozenset[tuple[str, str, tuple[str, ...]]] = frozenset()

    def scope_of(self, component: str, gate: str, argv: Sequence[str]) -> str:
        """The command's authority scope; an unlisted command defaults to WHOLE."""
        return self.scopes.get((component, gate), {}).get(tuple(argv), gpu_authority.WHOLE)

    def skip_disposition(self, component: str, gate: str, argv: Sequence[str]) -> str | None:
        """The skip disposition for one command under --no-gpu or --gpu-only, or None to run it.

        --no-gpu skips commands declared as GPU work (scope DECLARED) and runs everything else
        hidden. --gpu-only skips commands whose scope is FREE unless they are shared GPU-free
        prerequisites; every DECLARED and unmarked WHOLE command stays in --gpu-only.
        """
        scope = self.scope_of(component, gate, argv)
        if self.no_gpu and scope == gpu_authority.DECLARED:
            return gpu_authority.SKIPPED_NO_GPU
        if (
            self.gpu_only
            and scope == gpu_authority.FREE
            and (component, gate, tuple(argv)) not in self.prerequisites
        ):
            return gpu_authority.SKIPPED_GPU_ONLY
        return None

    def will_run(self, component: str, gate: str, argv: Sequence[str]) -> bool:
        """Whether this filter launches the given command."""
        return self.skip_disposition(component, gate, argv) is None


def validate_route_mode(*, no_gpu: bool, gpu_only: bool, route: str | None) -> None:
    """Refuse contradictory --no-gpu / --gpu-only and --route combinations."""
    if no_gpu and gpu_only:
        raise BuildError("--no-gpu and --gpu-only cannot both be set.", 2)
    if gpu_only and route == "cpu":
        raise BuildError("--gpu-only cannot be combined with --route cpu.", 2)
    if no_gpu and route == "gpu":
        raise BuildError("--no-gpu cannot be combined with --route gpu.", 2)


def validate_gpu_mode(args: argparse.Namespace) -> None:
    """Refuse contradictory --no-gpu / --gpu-only option combinations before dispatch."""
    no_gpu = bool(getattr(args, "no_gpu", False))
    gpu_only = bool(getattr(args, "gpu_only", False))
    validate_route_mode(no_gpu=no_gpu, gpu_only=gpu_only, route=getattr(args, "route", None))
    if (
        getattr(args, "verb", None) == "check"
        and (no_gpu or gpu_only)
        and (
            getattr(args, "full", False)
            or getattr(args, "changed", False)
            or getattr(args, "generated", False)
        )
    ):
        raise BuildError(
            "--no-gpu and --gpu-only apply only to scoped checks, not --full, --changed or "
            "--generated.",
            2,
        )
    if no_gpu and (
        getattr(args, "gpu_time_limit", None) is not None
        or getattr(args, "gpu_priority", None) is not None
    ):
        raise BuildError(
            "--no-gpu does not take the GPU lock; remove --gpu-time-limit and --gpu-priority.",
            2,
        )


def shared_gpu_free_commands(
    rows: tuple[dict[str, Any], ...], verb: str, route: str | None
) -> frozenset[tuple[str, str, tuple[str, ...]]]:
    """Commands declared both_gpu_free: GPU-free preparation that GPU-only runs still need."""
    return frozenset(
        (row["component_id"], gate, tuple(command))
        for row in rows
        for gate, commands in _routed(
            registered_gates(row["gates"], verb), row.get("development"), route
        ).items()
        for command, declared in commands
        if declared == "both_gpu_free"
    )


def harness_tests_run(
    selected: Sequence[QualityComponent], command_filter: GpuCommandFilter
) -> bool:
    """Whether any selected command that reads built .NET runners will launch."""
    resources = importlib.import_module("kamerton_quality.resource_classification")
    return any(
        command_filter.will_run(component.component_id, gate, argv)
        for component in selected
        for gate, commands in component.gates.items()
        if resources.reads_built_dotnet_runners(component.component_id, gate)
        for argv in commands
    )


def gpu_only_runner_builds(
    selected: list[QualityComponent],
    identifiers: set[str],
    command_filter: GpuCommandFilter,
) -> tuple[list[QualityComponent], frozenset[tuple[str, str, tuple[str, ...]]]]:
    """Keep .NET runner builds in --gpu-only when harness tests run; drop synthetic ones else."""
    if not harness_tests_run(selected, command_filter):
        return (
            [component for component in selected if component.component_id in identifiers],
            frozenset(),
        )
    prerequisites = frozenset(
        (component.component_id, "build", tuple(argv))
        for component in selected
        if component.component_id.startswith("dotnet_") and "build" in component.gates
        for argv in component.gates["build"]
    )
    return selected, prerequisites


def gpu_mode_name(*, no_gpu: bool, gpu_only: bool) -> str:
    """Stable envelope label for the active GPU selection mode."""
    if no_gpu:
        return "no_gpu"
    return "gpu_only" if gpu_only else "all"


def partial_notice(
    partial: Mapping[str, Any],
    commands: Sequence[Mapping[str, Any]],
    *,
    gpu_only: bool,
) -> str:
    """Human-readable stderr banner stating which work a partial run omitted."""
    not_run = ", ".join(partial["gates_not_run"]) or "none"
    skipped_count = len(partial["skipped_commands"])
    if gpu_only:
        ran = sum(
            1
            for entry in commands
            if entry.get("disposition") not in gpu_authority.SKIPPED_DISPOSITIONS
        )
        return (
            f"PARTIAL RUN (--gpu-only): {ran} command(s) ran, "
            f"{skipped_count} GPU-free command(s) skipped; "
            f"gates not run at all: {not_run}. This is not a full check."
        )
    return (
        f"PARTIAL RUN: {skipped_count} command(s) skipped as GPU work "
        f"(--no-gpu); gates not run at all: {not_run}. This is not a full check."
    )


def admitted_authority(args: argparse.Namespace) -> gpu_authority.GpuAuthority | None:
    """Validate GPU authority switches and inherited-lock guards without venv imports."""
    if getattr(args, "no_gpu", False) or args.verb not in {"build", "test", "check"}:
        return None
    authority = gpu_authority.from_environment(args.gpu_time_limit, args.gpu_priority)
    if authority is not None:
        gpu_authority.refuse_inherited_holder(authority.lock_path)
        authority.require_lock_file()
    return authority


def gpu_plan(
    rows: tuple[dict[str, Any], ...],
    verb: str,
    route: str | None,
    authority: gpu_authority.GpuAuthority,
) -> gpu_authority.GpuPlan:
    """How each command the selected rows run relates to the GPU authority."""
    scopes = plan_scopes(rows, verb, route)
    limits = {
        row["component_id"]: row["development"]["gpu_time_limit_seconds"]
        for row in rows
        if "development" in row and "gpu_time_limit_seconds" in row["development"]
    }
    return gpu_authority.GpuPlan(authority, scopes, limits)


OVERLAP_OBSERVATION_KEYS = (
    "overlap_failure_recovered_solo",
    "overlap_first_exit",
    "overlap_first_log",
    "solo_rerun_log",
)


def overlap_rerun_observation(
    *, first_exit: int, solo_exit: int, first_log: Path, solo_log: Path
) -> dict[str, Any]:
    """Structured observation fields recording an exclusive solo rerun after overlap failure."""
    return {
        "observed_exit": solo_exit,
        "overlap_failure_recovered_solo": solo_exit == 0,
        "overlap_first_exit": first_exit,
        "overlap_first_log": str(first_log),
        "solo_rerun_log": str(solo_log),
    }


def solo_rerun_job(base: gpu_authority.Job) -> gpu_authority.Job:
    """Exclusive solo-rerun counterpart for a shared GPU job that failed under overlap."""
    return gpu_authority.Job(
        base.scope,
        base.label,
        base.command,
        base.limit_seconds,
        exclusive=True,
        solo_rerun=True,
    )


def prepare_native_solo_state(
    root: Path,
    command: list[str],
    inputs: Mapping[str, str],
    logs: Path,
    identity: tuple[str, str, int],
) -> dict[str, str]:
    """Fresh per-attempt scratch and configure state before an exclusive native solo rerun."""
    solo_inputs = dict(inputs)
    if (identity[0], identity[1]) == ("rust_optimized", "test") and "TMPDIR" in solo_inputs:
        solo_scratch = logs / f"rust-optimized-tmp-solo-{identity[2]}"
        solo_scratch.mkdir(exist_ok=True)
        solo_inputs["TMPDIR"] = solo_scratch.resolve().as_posix()
    if configure_reuse.configure_roots(root, command) is not None:
        configure_reuse.forget(root, command)
    return solo_inputs


def run_native_gpu_job(
    authority: gpu_authority.GpuAuthority,
    job: gpu_authority.Job,
    launch: Callable[[gpu_authority.Lease | None], int],
    *,
    exclusive_timing: bool,
    cancel: threading.Event | None = None,
) -> tuple[int, gpu_authority.Lease | None]:
    """Run one native GPU job through GPU authority and lane coordinator, returning its lease."""
    concurrency = importlib.import_module("kamerton_quality.machine_concurrency")
    coordinator = concurrency.active_coordinator()
    held_lease: list[gpu_authority.Lease | None] = [None]
    if job.scope == gpu_authority.FREE or coordinator is None:

        def guarded(lease: gpu_authority.Lease | None) -> int:
            held_lease[0] = lease
            if exclusive_timing and lease is not None:
                raise BuildError(
                    f"timing-exclusive command {job.label} must not hold the GPU lock", 2
                )
            with concurrency.acquire_active(exclusive=exclusive_timing, cancel=cancel):
                return int(launch(lease))

        code = (
            int(authority.run(job, guarded))
            if cancel is None
            else int(authority.run(job, guarded, cancel=cancel))
        )
        return code, held_lease[0]
    if exclusive_timing:
        raise BuildError(f"timing-exclusive command {job.label} must not hold the GPU lock", 2)

    def with_gpu_lock(inner: Callable[[], int]) -> int:
        def invoke_with_lease(lease: gpu_authority.Lease | None) -> int:
            held_lease[0] = lease
            return inner()

        return (
            int(authority.run(job, invoke_with_lease))
            if cancel is None
            else int(authority.run(job, invoke_with_lease, cancel=cancel))
        )

    code = int(
        coordinator.run_under_gpu_lock(
            with_gpu_lock, lambda: int(launch(held_lease[0])), cancel=cancel
        )
    )
    return code, held_lease[0]


def run_native_overlap_recovery(
    base_job: gpu_authority.Job,
    first_exit: int,
    first_stem: Path,
    rerun: Callable[[gpu_authority.Job, Path], tuple[int | None, bool]],
) -> tuple[dict[str, Any], bool, int | None]:
    """Run one exclusive solo rerun after overlap failure; return (observation, stopped, exit)."""
    solo_stem = first_stem.with_name(f"{first_stem.name}.solo")
    solo_code, solo_stopped = rerun(solo_rerun_job(base_job), solo_stem)
    if solo_stopped:
        return {}, True, solo_code
    assert solo_code is not None
    observation = overlap_rerun_observation(
        first_exit=first_exit, solo_exit=solo_code, first_log=first_stem, solo_log=solo_stem
    )
    return observation, False, solo_code


def stopped_row_observation(
    root: Path,
    row: GateRow,
    observed: int | None,
    stopped_disposition: str,
) -> dict[str, Any]:
    """Build the observation dictionary for a native row stopped by --fail-fast."""
    if observed is not None:
        importlib.import_module("kamerton_build.dotnet_stamp").after_row(root, row, observed)
        return {"observed_exit": observed, "disposition": stopped_disposition}
    return {"status": "unavailable", "disposition": stopped_disposition}


def native_command_record(
    row: GateRow,
    observation: Mapping[str, object],
    launched: Mapping[tuple[str, str, int], list[str]],
    stopped_disposition: str,
) -> dict[str, Any] | None:
    """Format one observed native row for the command report, including overlap recovery fields."""
    identity = (row.component.component_id, row.gate, row.index)
    disposition = observation.get("disposition")
    flagged = (
        disposition in gpu_authority.SKIPPED_DISPOSITIONS or disposition == stopped_disposition
    )
    if identity not in launched and not flagged:
        return None
    extra = {key: observation[key] for key in OVERLAP_OBSERVATION_KEYS if key in observation}
    return {
        "component": identity[0],
        "gate": identity[1],
        "argv": launched.get(identity, list(row.argv)),
        "observed_exit": observation.get("observed_exit"),
        **({"disposition": disposition} if flagged else {}),
        **extra,
    }
