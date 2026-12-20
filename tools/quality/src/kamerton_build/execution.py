"""Dispatch native commands through the family executor, without a scheduler."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NoReturn

from . import (
    changed_components,
    command_runner,
    fail_fast_errors,
    gpu_authority,
    gpu_routing,
    native_rows,
    pinned_cpu,
    process_environment,
    shared_tools,
)
from .adapters import load
from .adapters.dotnet_tools import restore_local_tools
from .adapters.julia import setup_shared_depot
from .doctor import admit_with_override, inspect, matched_tool_record
from .prerequisites import host_prerequisites
from .registry import BuildError, Registry

if TYPE_CHECKING:
    from kamerton_quality.gate_registry import QualityComponent

CALLER_VARIABLES = process_environment.CALLER_VARIABLES
OFFLINE = process_environment.OFFLINE
SETUP_VARIABLES = process_environment.SETUP_VARIABLES
BOOTSTRAP = "tools/quality/src/kamerton_quality/bootstrap.py"


def caller_environment() -> dict[str, str]:
    return process_environment.caller_environment(CALLER_VARIABLES)


def environment(*, setup: bool = False, root: Path | None = None) -> dict[str, str]:
    return process_environment.environment(caller_environment(), setup=setup, root=root)


def run_command(
    root: Path,
    argv: list[str],
    *,
    setup: bool = False,
    inputs: Mapping[str, str] | None = None,
    output: BinaryIO | None = None,
) -> int:
    child = environment(setup=setup, root=root)
    return command_runner.run_with_environment(root, argv, child, inputs=inputs, output=output)


print_command = command_runner.print_command


def run_verification(root: Path, argv: list[str], *, supervised: bool = False) -> int:
    """The existing integrated verifier authenticates caller policy and owns native children.

    Running with the GPU authority or ``--fail-fast``, the verifier runs under a supervisor that
    ends everything it started. The verifier itself acquires the GPU authority per GPU command and
    strips the authority variables from every command it starts.
    """
    print_command(argv)
    environment_ = process_environment.verification_environment()
    if not (supervised or "--fail-fast" in argv):
        return subprocess.run(
            argv, cwd=root, env=environment_, check=False, stdout=sys.stderr
        ).returncode
    resources = importlib.import_module("kamerton_quality.execution_resources")
    route = resources.StreamRoute(
        stdout_target=sys.stderr.buffer,
        supervised=True,
    )
    return int(resources.run_forwarded(argv, cwd=root, env=environment_, route=route))


def require_tools(
    registry: Registry, rows: tuple[dict[str, Any], ...], route: str | None = None
) -> dict[str, Any]:
    registry.require_checkout(rows)
    report = inspect(registry, rows, route=route)
    unavailable = [row["family"] for row in report["toolchains"] if row["status"] != "ready"]
    if unavailable:
        raise BuildError(f"Missing/mismatched toolchain: {', '.join(unavailable)}; run doctor.")
    return matched_tool_record(report)


def admit_tools(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    *,
    allow_version_mismatch: bool = False,
    route: str | None = None,
) -> dict[str, Any]:
    if allow_version_mismatch:
        return admit_with_override(registry, rows, route=route)
    record = require_tools(registry, rows, route)
    return record if isinstance(record, dict) else {}


# Setup writes the tool locator once the project environment exists. Test children use it
# to find git and Julia without inheriting the parent's search path.
STAGE_TEST_TOOLS = (
    ".venv/bin/python",
    "-m",
    "kamerton_quality",
    "stage-test-tools",
    "--repository-root",
    ".",
)


def setup(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    *,
    allow_version_mismatch: bool = False,
    route: str | None = None,
) -> dict[str, Any]:
    tool_override = admit_tools(
        registry, rows, allow_version_mismatch=allow_version_mismatch, route=route
    )
    pin = registry.version("python")
    host = "python" + ".".join(pin.split(".")[:2])
    argv = [host, BOOTSTRAP, "--repository-root", str(registry.root), "--quality-only"]
    for row in rows:
        if row["development"]["runtime_lock"]:
            argv.extend(("--engine", row["component_id"]))
    commands = [argv]
    for row in rows:
        if row["development"]["family"] != "julia":
            commands.extend(load(row["development"]["family"]).setup_commands(row, registry))
    rust_selected = any(row["development"]["family"] == "rust" for row in rows)
    commands.append([*STAGE_TEST_TOOLS, *(("--include-rust",) if rust_selected else ())])
    seen: set[tuple[str, ...]] = set()
    for command in commands:
        if tuple(command) not in seen:
            seen.add(tuple(command))
            code = run_command(registry.root, command, setup=True)
            if code:
                raise BuildError(
                    f"Setup command failed ({code}); repair the named native cache/tool.", 1
                )
    if any(row["development"]["family"] == "julia" for row in rows):
        seen.update(
            setup_shared_depot(
                registry,
                lambda argv, offline, inputs: run_command(
                    registry.root, argv, setup=not offline, inputs=inputs
                ),
            )
        )
    if any(row["development"]["family"] == "dotnet" for row in rows):
        # Offline: NuGet's only source is the work folder's copy of the reviewed packages.
        seen.update(
            restore_local_tools(
                registry.root,
                shared_tools.SHARED_TOOLS_ROOT,
                lambda argv: run_command(registry.root, argv),
            )
        )
    return {
        "scope": [row["component_id"] for row in rows],
        "commands": len(seen),
        "download_boundary": "setup",
        "release_evidence": False,
        **tool_override,
    }


def _quality_python(root: Path) -> Path:
    """The work folder's quality interpreter, behind its authenticated shared-tools locator."""
    if not shared_tools.locator_present(root, shared_tools.QUALITY_ENVIRONMENT):
        # Callers report the absent environment with their own setup instruction.
        return root / shared_tools.QUALITY_ENVIRONMENT / "bin" / "python"
    try:
        environment = shared_tools.locate(
            root,
            shared_tools.QUALITY_ENVIRONMENT,
            "python-quality",
            shared_tools.python_lock_inputs(root, shared_tools.QUALITY_LOCK),
        )
    except (shared_tools.SharedToolError, OSError) as error:
        raise BuildError(f"{error}; run setup for this engine/family.") from error
    return environment / "bin" / "python"


def selected_quality_host(root: Path) -> bool:
    """Whether this process is the selected checkout's quality host: its code and environment.

    Every work folder's .venv names the same shared environment, so the interpreter alone no
    longer shows which checkout's tooling code is running.
    """
    return (
        root.resolve() == shared_tools.CHECKOUT_ROOT
        and Path(sys.prefix).resolve() == (root / shared_tools.QUALITY_ENVIRONMENT).resolve()
    )


def _quality_ready(root: Path) -> None:
    host = _quality_python(root)
    if not host.is_file():
        raise BuildError("Missing .venv/bin/python; run setup for this engine/family.")
    if not selected_quality_host(root):
        raise BuildError("Use the setup-created .venv interpreter for native gate dispatch.")
    bootstrap = importlib.import_module("kamerton_quality.bootstrap")
    try:
        bootstrap._verify_runtime(host, root)
        bootstrap._verify_inventory(
            host, root, bootstrap.locked_versions(root / "requirements/quality.lock.txt")
        )
    except (RuntimeError, OSError) as error:
        raise BuildError(str(error) + "; run setup for this selection.") from error


def _selected_components(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    verb: str,
    route: str | None = None,
    comparison_ref: str | None = None,
) -> tuple[list[QualityComponent], set[str]]:
    gate_registry = importlib.import_module("kamerton_quality.gate_registry")

    identifiers = {row["component_id"] for row in rows}
    if verb == "check":
        registry.require_checkout(registry.components)
        all_engines = {row["component_id"] for row in registry.select(None, None)}
        complete_roster = identifiers == all_engines
        identifiers.update(
            row["component_id"]
            for row in registry.components
            if row["component_id"] in registry.configuration["shared_components"]
            and complete_roster
        )
        if comparison_ref is not None and not complete_roster:
            # A scoped check also runs the shared components its change touches.
            identifiers |= changed_components.changed_shared(
                registry.root,
                registry.components,
                registry.configuration["shared_components"],
                comparison_ref,
            )
    components = gate_registry.load_quality_components(
        registry.root / "spec/quality-gates.json", registry.root
    )
    selected = []
    metadata = {row["component_id"]: row["development"] for row in rows}
    verified_runtimes: set[str] = set()
    for identifier, information in metadata.items():
        if information["runtime_lock"] is not None:
            changed_components.require_engine_runtime(registry.root, identifier, verified_runtimes)
    for component in components:
        if component.component_id not in identifiers:
            continue
        registered = gpu_routing.registered_gates(component.gates, verb)
        gates = gpu_routing.routed_gates(registered, metadata.get(component.component_id), route)
        if registered and not gates:
            raise BuildError(
                f"{component.component_id} declares no {verb} command for --route {route}; "
                "nothing would run.",
                2,
            )
        if not gates:
            continue
        for engine_id in changed_components.referenced_engine_runtimes(gates):
            changed_components.require_engine_runtime(registry.root, engine_id, verified_runtimes)
        _validate_gates(registry, component.component_id, gates, metadata)
        selected.append(replace(component, gates=gates))
    return _with_runner_builds(components, selected, verb), identifiers


def _with_runner_builds(
    components: Sequence[QualityComponent], selected: list[QualityComponent], verb: str
) -> list[QualityComponent]:
    """A check or test that runs the harness tests also builds the .NET runners they start.

    The harness tests read the runners the dotnet build gates leave behind and refuse a runner
    built from other sources, so their rows may not run before those builds, whichever family was
    asked for. Only the build gate is added; a selected dotnet component keeps its own gates.
    """
    resources = importlib.import_module("kamerton_quality.resource_classification")
    if verb not in {"check", "test"} or not any(
        resources.reads_built_dotnet_runners(component.component_id, gate)
        for component in selected
        for gate in component.gates
    ):
        return selected
    chosen = {component.component_id: component for component in selected}
    for component in components:
        if component.component_id.startswith("dotnet_") and "build" in component.gates:
            existing = chosen.get(component.component_id)
            gates = {"build": component.gates["build"], **(existing.gates if existing else {})}
            chosen[component.component_id] = replace(component, gates=gates)
    return list(chosen.values())


def _validate_gates(
    registry: Registry,
    identifier: str,
    gates: Mapping[str, Sequence[tuple[str, ...]]],
    metadata: dict[str, Any],
) -> None:
    if identifier not in metadata:
        return
    family = metadata[identifier]["family"]
    adapter = load(family)
    for commands in gates.values():
        for command in commands:
            adapter.validate(list(command), registry.version(family))


def validate_registered(registry: Registry, rows: tuple[dict[str, Any], ...]) -> None:
    registry.require_checkout(rows)
    metadata = {row["component_id"]: row["development"] for row in rows}
    for row in rows:
        _validate_gates(registry, row["component_id"], row["gates"], metadata)
        standalone = row["development"].get("standalone_cpu_gates")
        if standalone is not None:
            _validate_gates(registry, row["component_id"], standalone, metadata)


def _global_checks(
    root: Path, comparison_ref: str | None = None, *, fail_fast: bool = False
) -> bool:
    gates = importlib.import_module("kamerton_quality.gate_registry")
    manual = importlib.import_module("kamerton_quality.manual_core.manual_core")
    architecture = importlib.import_module("kamerton_quality.architecture_edges.architecture_edges")
    controls = importlib.import_module("kamerton_quality.checker_controls.checker_controls")
    with redirect_stdout(sys.stderr):
        controls._source_control(root)
        whole_tree = bool(
            gates.run_source_tree_checks(root, manual.check_manual_core, comparison_ref)
            and architecture.run_gate(root)
        )
        if fail_fast and not whole_tree:
            return False
        return changed_components.changed_file_checks(root, comparison_ref) and whole_tree


def _native_admission(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    verb: str,
    route: str | None,
    options: NativeOptions,
) -> tuple[str | None, dict[str, Any]]:
    """Everything that must hold before any native gate launches."""
    resources = importlib.import_module("kamerton_quality.resource_classification")
    try:
        resources.worker_count()  # an invalid lane setting refuses before anything launches
    except ValueError as error:
        raise BuildError(str(error), 2) from error
    comparison_ref = options.comparison_ref
    if verb == "check":
        gates = importlib.import_module("kamerton_quality.gate_registry")
        try:
            comparison_ref = gates.require_comparison_ref(comparison_ref)
        except ValueError as error:
            raise BuildError(str(error), 2) from error
    gpu_routing.require_route(rows, route)
    tool_override = admit_tools(
        registry, rows, allow_version_mismatch=options.allow_tool_version_mismatch, route=route
    )
    _quality_ready(registry.root)
    caller = caller_environment()
    for family in {row["development"]["family"] for row in rows}:
        guard = getattr(load(family), "require_environment", None)
        if guard is not None:
            guard(caller)
    return comparison_ref, tool_override


def source_banner(root: Path) -> str:
    """The commit a run starts on and whether the worktree matches it, for the top of its log."""
    executable = shared_tools.git_executable(root)

    def git(*arguments: str) -> str:
        done = subprocess.run(
            [executable, "-C", str(root), *arguments], capture_output=True, text=True, check=False
        )
        return done.stdout.strip() if done.returncode == 0 else ""

    commit = git("rev-parse", "HEAD") or "unknown commit"
    state = "worktree clean" if not git("status", "--porcelain") else "worktree NOT clean"
    return f"source: {commit}, {state}"


@dataclass(frozen=True, slots=True)
class NativeOptions:
    """What a native run takes besides its selection: the change base and GPU mode/authority."""

    comparison_ref: str | None = None
    gpu: gpu_authority.GpuPlan | None = None
    # The no-GPU mode: every command runs with the GPU hidden and without the lock, and a command
    # its row declares GPU work is not run. Never combined with the authority or gpu_only.
    no_gpu: bool = False
    scopes: Mapping[tuple[str, str], Mapping[tuple[str, ...], str]] | None = None
    # The GPU-only mode: skips commands marked GPU-free unless they are declared shared
    # preparation for GPU work; unmarked commands stay included so unproven work keeps the lock.
    gpu_only: bool = False
    gpu_prerequisites: frozenset[tuple[str, str, tuple[str, ...]]] = frozenset()
    fail_fast: bool = False
    allow_tool_version_mismatch: bool = False

    def __post_init__(self) -> None:
        if self.no_gpu and self.gpu_only:
            raise BuildError("--no-gpu and --gpu-only cannot both be set.", 2)
        if self.no_gpu and self.gpu is not None:
            raise BuildError("--no-gpu cannot be combined with the GPU authority.", 2)

    def command_filter(self) -> gpu_routing.GpuCommandFilter:
        active_scopes = self.gpu.scopes if self.gpu is not None else (self.scopes or {})
        return gpu_routing.GpuCommandFilter(
            self.no_gpu, self.gpu_only, active_scopes, self.gpu_prerequisites
        )


def native(
    registry: Registry,
    rows: tuple[dict[str, Any], ...],
    verb: str,
    route: str | None,
    options: NativeOptions | None = None,
) -> dict[str, Any]:
    options = options or NativeOptions()
    gpu_routing.validate_route_mode(no_gpu=options.no_gpu, gpu_only=options.gpu_only, route=route)
    comparison_ref, tool_override = _native_admission(registry, rows, verb, route, options)
    if (options.no_gpu or options.gpu_only) and options.gpu is None and options.scopes is None:
        scopes = gpu_routing.plan_scopes(registry.rows_with_shared(rows), verb, route)
        options = replace(options, scopes=scopes)
    # Installed quality dependencies are needed only past this point.
    selected, identifiers = _selected_components(registry, rows, verb, route, comparison_ref)
    if options.gpu_only:
        selected, runner_builds = gpu_routing.gpu_only_runner_builds(
            selected, identifiers, options.command_filter()
        )
        prerequisites = (
            options.gpu_prerequisites
            | gpu_routing.shared_gpu_free_commands(rows, verb, route)
            | runner_builds
        )
        options = replace(options, gpu_prerequisites=prerequisites)
    rust_environment = importlib.import_module(
        "kamerton_quality.coverage_rust.coverage_rust_environment"
    )
    cargo_inputs = dict(
        rust_environment.registered_routed_gate_inputs(
            registry.root, rows, selected, route, os.environ
        )
    )
    print(source_banner(registry.root), file=sys.stderr)
    skipped_global = verb == "check" and options.gpu_only
    if (
        verb == "check"
        and not skipped_global
        and not _global_checks(registry.root, comparison_ref, fail_fast=options.fail_fast)
    ):
        fail_fast_errors.raise_global_guard_failure(selected, fail_fast=options.fail_fast)
    resources = importlib.import_module("kamerton_quality.execution_resources")
    logs = resources.fresh_log_directory(registry.root, f"native-{verb}")
    print(f"per-command logs: {logs}", file=sys.stderr)
    passed, commands = native_rows.run_rows(
        registry, selected, replace(options, comparison_ref=comparison_ref), cargo_inputs, logs
    )
    partial = native_rows.partial_summary(
        selected, commands, skipped_gates=("global_checks",) if skipped_global else ()
    )
    if partial["partial"]:
        notice = gpu_routing.partial_notice(partial, commands, gpu_only=options.gpu_only)
        print(notice, file=sys.stderr)
    if not passed:
        fail_fast_errors.raise_native_gate_failure(commands, logs, fail_fast=options.fail_fast)
    not_applicable = [
        row["component_id"] for row in rows if verb == "build" and row["kind"] == "interpreted"
    ]
    return {
        "scope": sorted(identifiers),
        "commands": commands,
        **partial,
        "gpu_mode": gpu_routing.gpu_mode_name(no_gpu=options.no_gpu, gpu_only=options.gpu_only),
        "native_build_not_applicable": not_applicable,
        "check_kind": "scoped_native_development",
        "comparison_ref": comparison_ref,
        "command_logs": str(logs),
        "release_evidence": False,
        **tool_override,
    }


def dispatch_quality_host(
    registry: Registry, argv: list[str], *, integrated_verification: bool = False
) -> dict[str, Any]:
    """Re-enter only native/bench commands through the selected checkout's installed host."""
    python = _quality_python(registry.root)
    if not python.is_file():
        raise BuildError("Missing quality environment; run setup for the selected engine.")
    command = [
        str(python),
        str(registry.root / "tools/quality/src/kamerton_build/entry.py"),
        *argv,
    ]
    if "--json" not in command:
        command.append("--json")
    command.extend(("--repository-root", str(registry.root)))
    if integrated_verification:
        child = process_environment.verification_environment()
        print_command(command)
    else:
        child = environment(root=registry.root)
        # Only the re-entered host sees GPU authority settings and explicit browser selection;
        # ordinary child commands never inherit them unless scoped by native_rows.
        forwarded = process_environment.GPU_AUTHORITY_VARIABLES | {
            host_prerequisites.BROWSER_ENV_VAR
        }
        child.update({name: value for name, value in os.environ.items() if name in forwarded})
        print_command(command, child)
    returncode, stdout = fail_fast_errors.run_host_child(
        python, registry.root, command, child, supervised="--fail-fast" in argv
    )
    return fail_fast_errors.parse_host_child_envelope(returncode, stdout)


# The bench verb that computes canonical reference answers, in NUMERICS-001's pinned profile.
REFERENCE_ANSWER = "reference-answer"
_BENCHMARK_LEASE_INPUTS = frozenset(
    {gpu_authority.SWITCH, "KAMERTON_GPU_RUN_MODE", "KAMERTON_GPU_SLOT"}
)


def _bench_verb(arguments: Sequence[str]) -> str | None:
    """The benchmark command's verb: its first argument that is not an option."""
    return next((argument for argument in arguments if not argument.startswith("-")), None)


def _pinned_generation_child(
    command: Sequence[str], child: Mapping[str, str], root: Path
) -> dict[str, str]:
    """The reference-answer child gets NUMERICS-001's pinned controls, as the Rust coverage child
    does; a CPU that cannot run the pinned OpenBLAS core is refused before launch."""
    pinned = process_environment.with_pinned_generation_controls(child, root)
    refusal = pinned_cpu.command_refusal(command, pinned)
    if refusal is not None:
        raise BuildError(f"bench {REFERENCE_ANSWER} cannot run here: {refusal}", 3)
    return pinned


def benchmark(registry: Registry, arguments: list[str], *, structured: bool) -> NoReturn:
    python = _quality_python(registry.root)
    if not python.is_file():
        raise BuildError("Missing quality environment; run setup for the selected engine.")
    command = [
        str(python),
        "-m",
        "kamerton_benchmark",
        *arguments,
    ]
    output_flag = "--jsonl" if arguments[:1] == ["watch"] else "--json"
    if structured and output_flag not in arguments:
        command.append(output_flag)
    child = environment(root=registry.root)
    if _bench_verb(arguments) == REFERENCE_ANSWER:
        child = _pinned_generation_child(command, child, registry.root)
    print_command(command, child)
    # Only the benchmark coordinator rechecks the inherited lock and slot restrictions.
    # These are not engine inputs and do not belong in the recorded command environment.
    child.update(process_environment.caller_environment(_BENCHMARK_LEASE_INPUTS))
    os.chdir(registry.root)
    os.execve(str(python), command, child)
