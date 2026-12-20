"""Coverage runner state and closed child-command dispatch.

Lifecycle preparation, evidence binding and failure handling remain in coverage_execution.
Callbacks preserve the runner's command-launch and environment-validation seams.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from kamerton_build import process_environment

from .. import (
    coverage_rust_build,
    execution_cancellation,
    execution_resources,
    integrated_gpu_authority,
)
from ..coverage_core import coverage_architecture, coverage_artifacts
from ..coverage_core.coverage_gate import CoverageError
from ..coverage_core.coverage_gate import CoveragePaths as _CoveragePaths
from ..coverage_cpp import coverage_cpp as _coverage_cpp
from ..coverage_cpp import coverage_cpp_environment, coverage_cpp_input
from ..coverage_dotnet import coverage_dotnet_build
from ..coverage_julia import coverage_julia, coverage_julia_bridge, coverage_julia_input
from ..coverage_rust import coverage_rust_environment, coverage_rust_input
from . import (
    coverage_environment,
    coverage_failure,
    coverage_outer,
    coverage_python_core,
    coverage_python_runtime,
)

coverage_cpp = _coverage_cpp
CoveragePaths = _CoveragePaths


def bound_input(value: tuple[str, Mapping[str, object]] | None) -> tuple[str, Mapping[str, object]]:
    if value is None:
        raise coverage_dotnet_build.DotnetBuildError("the forced .NET build was skipped")
    return value


def updated_binding(
    root: Path, command_id: object, current: Mapping[str, object] | None
) -> Mapping[str, object] | None:
    return coverage_outer.updated_raw_binding(root, command_id, current)


def initialize_dotnet_round(state: _RunState, commands: Sequence[Mapping[str, object]]) -> None:
    coverage_failure.begin_round(state.root, state.prebuild_sha256, commands)
    state.journal_started = True
    if state.dotnet_host is None:
        raise coverage_dotnet_build.DotnetBuildError("the activated dotnet host is absent")
    state.runtime_attestation = coverage_environment.runtime_attestation(
        state.root, state.environment, state.dotnet_host, coverage_dotnet_build.RUNTIME_REQUIREMENTS
    )
    coverage_dotnet_build.require_raw_absent(state.root / coverage_artifacts.DOTNET_RAW_PATH)
    _clear_regular(coverage_dotnet_build.restore_paths(state.root))


def stage_test_git_executable(
    root: Path,
    runner_environment: Mapping[str, str],
    rust_environment: coverage_rust_environment.RustCoverageEnvironment | None = None,
) -> None:
    try:
        coverage_environment.stage_test_git_executable(
            root, runner_environment, rust_environment=rust_environment
        )
    except OSError as error:
        raise CoverageError("COV001_COMMAND_FAILED", str(error)) from error


def repository_paths(arguments: argparse.Namespace) -> CoveragePaths:
    root = cast(Path, arguments.repository_root).resolve()
    return CoveragePaths(
        checker_registry_path=root / cast(Path, arguments.checker_registry),
        configuration_path=root / cast(Path, arguments.configuration),
        decision_path=root / cast(Path, arguments.decision),
        engine_registry_path=root / cast(Path, arguments.engine_registry),
        quality_lock_path=root / cast(Path, arguments.quality_lock),
        quality_registry_path=root / cast(Path, arguments.quality_registry),
        source_ownership_path=root / cast(Path, arguments.source_ownership),
    )


def default_coverage_paths(root: Path) -> CoveragePaths:
    return CoveragePaths(
        checker_registry_path=root / "spec/checker-registry.json",
        configuration_path=root / "spec/coverage/python.coveragerc",
        decision_path=root / "spec/decisions/COV-001.json",
        engine_registry_path=root / "spec/engines.json",
        quality_lock_path=root / "requirements/quality.lock.txt",
        quality_registry_path=root / "spec/quality-gates.json",
        source_ownership_path=root / "spec/source-ownership.json",
    )


def _base_environment(execution: Mapping[str, object]) -> dict[str, str]:
    policy = cast(Mapping[str, object], execution["environment"])
    environment = os.environ.copy()
    for name in cast(list[str], policy["remove"]):
        environment.pop(name, None)
    environment.update(cast(Mapping[str, str], policy["overrides"]))
    return environment


def _clear_regular(paths: Sequence[Path]) -> None:
    for path in paths:
        if path.is_symlink() or (path.exists() and not path.is_file()):
            raise coverage_dotnet_build.DotnetBuildError(f"unsafe stale build path: {path}")
        path.unlink(missing_ok=True)


@dataclass(slots=True)
class _RunState:
    root: Path
    paths: CoveragePaths
    environment: Mapping[str, str]
    dotnet_active: bool
    architecture_binding: coverage_architecture.ArchitectureBinding | None = None
    dotnet_host: coverage_environment.DotnetHost | None = None
    bound: tuple[str, Mapping[str, object]] | None = None
    prebuild_sha256: str = ""
    restore_files: Sequence[Mapping[str, object]] = ()
    build_commands: list[Mapping[str, object]] = field(default_factory=list)
    build_exits: list[int] = field(default_factory=list)
    dotnet_build_trees: Mapping[str, str] = field(default_factory=dict)
    observations: list[Mapping[str, object]] = field(default_factory=list)
    command_timings: dict[str, float] = field(default_factory=dict)
    python_core_observations: dict[str, Mapping[str, object]] = field(default_factory=dict)
    raw_binding: Mapping[str, object] | None = None
    failure_exits: dict[str, int | None] = field(
        default_factory=lambda: {"build": None, "restore": None, "test": None}
    )
    runtime_attestation: Mapping[str, object] | None = None
    lifecycle: Mapping[str, object] | None = None
    journal_started: bool = False
    rust_active: bool = False
    rust_collection_started: bool = False
    rust_environment: coverage_rust_environment.RustCoverageEnvironment | None = None
    rust_selected_engines: frozenset[str] | None = None
    canonical_suite_active: bool = False
    canonical_suite_collection_started: bool = False
    cpp_active: bool = False
    cpp_collection_started: bool = False
    cpp_environment: coverage_cpp_environment.CppCoverageEnvironment | None = None
    test_reuse_context: Mapping[str, object] | None = None
    julia_active: bool = False
    julia_collection_started: bool = False
    julia_bridge_collection_started: bool = False
    julia_host: Path | None = None
    julia_environment: Mapping[str, str] | None = None
    julia_precompiled_routes: set[str] = field(default_factory=set)
    # Set while commands run side by side, so each keeps its own output log there.
    log_directory: Path | None = None
    fail_fast: bool = False


def command_log_stem(state: _RunState, command: Mapping[str, object]) -> Path | None:
    return None if state.log_directory is None else state.log_directory / str(command["id"])


class UnimplementedEnvironmentError(CoverageError):
    """A coverage command names a child environment this runner does not implement for it."""

    def __init__(self, message: str) -> None:
        super().__init__("COV001_INVALID_INPUT", message)


_ENVIRONMENT_OWNERS: Mapping[str, frozenset[str]] = {
    "rust_coverage_child": frozenset({"rust_llvm_cov_json"}),
    coverage_environment.PYTHON_TRITON_CHILD_ID: frozenset({"python_triton_coverage_run"}),
    **{
        environment_id: frozenset({f"{engine}_coverage_run"})
        for environment_id, (
            engine,
            _package,
            _lock,
        ) in coverage_python_runtime.SDK_CHILDREN.items()
    },
    coverage_cpp_environment.CPP_ENVIRONMENT_ID: coverage_cpp_input.CPP_ALL_COMMAND_IDS,
    coverage_julia_input.JULIA_ENVIRONMENT_ID: (
        coverage_julia_input.JULIA_NATIVE_PROCESS_COMMAND_IDS
    ),
    coverage_julia_bridge.BRIDGE_ENVIRONMENT_ID: frozenset(
        coverage_julia_bridge.BRIDGE_COMMAND_IDS
    ),
}


def require_runner_environment(command: Mapping[str, object]) -> None:
    """Refuse a declared environment that would otherwise be replaced by closed_child."""

    environment_id = command.get("environment_id")
    if environment_id is None:
        return
    owners = (
        _ENVIRONMENT_OWNERS.get(environment_id, frozenset())
        if isinstance(environment_id, str)
        else frozenset()
    )
    if command.get("id") not in owners:
        raise UnimplementedEnvironmentError(
            f"coverage command {command.get('id')} names environment_id {environment_id!r}, "
            "which this runner does not implement for it"
        )


def require_runner_environments(
    execution: Mapping[str, object],
    commands: Sequence[Mapping[str, object]],
    *,
    closed: bool,
    require_environment: Callable[[Mapping[str, object]], None],
) -> None:
    """Check every active command before any launch; the closed path also checks the default."""

    policy = execution.get("environment")
    declared = policy.get("default_environment_id") if isinstance(policy, dict) else None
    if closed and declared not in (None, "closed_child"):
        raise UnimplementedEnvironmentError(
            f"default_environment_id {declared!r} is not closed_child"
        )
    for command in commands:
        require_environment(command)
        environment_id = command.get("environment_id")
        if (
            isinstance(environment_id, str)
            and environment_id in coverage_python_runtime.SDK_CHILDREN
        ):
            if not isinstance(policy, dict):
                raise UnimplementedEnvironmentError("Python SDK child policy is absent")
            coverage_python_runtime.require_child_policy(policy, environment_id)


def _before_cpp_command(root: Path, command_id: object) -> None:
    """Start the C++ collection without stale profiles, list them for merge, keep the raw fresh."""

    if command_id == "cpp_coverage_configure":
        coverage_cpp_input.clear_stale_profiles(root)
    elif command_id == "cpp_coverage_merge":
        coverage_cpp_input.write_profile_list(root)
    elif command_id == coverage_artifacts.CPP_COLLECTION_COMMAND_ID:
        coverage_cpp.require_raw_absent(root)


def _launch_cpp_command(
    state: _RunState, command: Mapping[str, object], argv: tuple[str, ...]
) -> tuple[tuple[str, ...], int]:
    """Launch one C++ command in its closed child; the export's stdout creates the raw report."""

    if state.cpp_environment is None:
        raise coverage_cpp_environment.CppEnvironmentError("the C++ coverage environment is absent")
    process_argv = coverage_cpp_environment.require_cpp_process_argv(
        argv, state.cpp_environment.host
    )
    if command.get("id") == coverage_cpp_input.CPP_KOKKOS_COMMAND_IDS[0]:
        process_argv = coverage_cpp_environment.kokkos_configure_argv(
            process_argv, state.cpp_environment.kokkos_roots
        )
    child = state.cpp_environment.child
    if command.get("environment_id") == coverage_julia_bridge.BRIDGE_ENVIRONMENT_ID:
        child = {
            **child,
            "XLA_REACTANT_GPU_PREALLOCATE": "false",
            "XLA_REACTANT_GPU_MEM_FRACTION": "0.25",
        }
    stdout_path = command.get("stdout_path")
    stem = command_log_stem(state, command)
    if not isinstance(stdout_path, str):
        return argv, execution_resources.run_forwarded(
            process_argv, cwd=state.root, env=child, log_stem=stem
        )
    raw = state.root / stdout_path
    raw.parent.mkdir(parents=True, exist_ok=True)
    with raw.open("xb") as stdout:
        return argv, execution_resources.run_forwarded(
            process_argv,
            cwd=state.root,
            env=child,
            log_stem=stem,
            route=execution_resources.StreamRoute(stdout_target=stdout),
        )


def launch_command(
    state: _RunState,
    command: Mapping[str, object],
    *,
    require_environment: Callable[[Mapping[str, object]], None],
    launch_cpp: Callable[
        [_RunState, Mapping[str, object], tuple[str, ...]], tuple[tuple[str, ...], int]
    ],
) -> tuple[tuple[str, ...], int]:
    require_environment(command)
    command_id = command.get("id")
    argv = tuple(cast(list[str], command["argv"]))
    cancel = execution_cancellation.current_cancellation()
    dispatch = (
        (lambda: launch_cpp(state, command, argv))
        if command_id
        in (
            *coverage_cpp_input.CPP_ALL_COMMAND_IDS,
            *coverage_julia_bridge.BRIDGE_COMMAND_IDS,
        )
        else (lambda: launch_standard_command(state, command, argv))
    )
    return integrated_gpu_authority.run_coverage_command(
        command,
        dispatch,
        cancel=None if cancel is None else cancel.event,
    )


def python_coverage_data_paths(root: Path, coverage_file: str) -> tuple[Path, ...]:
    """Return the combined Python coverage database and any parallel-mode shard files."""
    data = root / coverage_file
    paths: list[Path] = []
    if data.exists() or data.is_symlink():
        paths.append(data)
    if data.parent.is_dir():
        paths.extend(
            candidate
            for candidate in sorted(data.parent.glob(f"{data.name}.*"))
            if candidate.exists() or candidate.is_symlink()
        )
    return tuple(paths)


def _python_child_environment(state: _RunState, argv: tuple[str, ...]) -> Mapping[str, str]:
    if argv and argv[0] == ".venv/bin/python" and state.julia_environment is not None:
        return {
            name: value
            for name, value in state.julia_environment.items()
            if name
            not in {
                "KAMERTON_SOURCE_COMMIT",
                "KAMERTON_SOURCE_TREE",
                "KAMERTON_SOURCE_BINDING_REFERENCE",
            }
        }
    return state.environment


def launch_standard_command(
    state: _RunState,
    command: Mapping[str, object],
    argv: tuple[str, ...],
) -> tuple[tuple[str, ...], int]:
    command_id = command.get("id")
    stem = command_log_stem(state, command)
    if command_id in coverage_julia_input.JULIA_NATIVE_PROCESS_COMMAND_IDS:
        return coverage_julia_input._launch_julia_command(
            state, argv, UnimplementedEnvironmentError, log_stem=stem
        )
    process_argv = argv
    child_environment = _python_child_environment(state, argv)
    if command_id == "rust_llvm_cov_json":
        if state.rust_environment is None:
            raise coverage_rust_environment.RustEnvironmentError(
                "the Rust coverage environment is absent"
            )
        return argv, (
            coverage_rust_build.run_collector(
                state.root,
                argv,
                state.rust_environment,
                log_stem=stem,
                selected_engines=state.rust_selected_engines,
            )
            if state.rust_selected_engines is not None
            else coverage_rust_build.run_collector(
                state.root, argv, state.rust_environment, log_stem=stem
            )
        )
    triton_cache: str | None = None
    if command.get("environment_id") == coverage_environment.PYTHON_TRITON_CHILD_ID:
        child_environment = coverage_environment.python_triton_child(state.root, child_environment)
        triton_cache = child_environment.get("TRITON_CACHE_DIR")
    try:
        environment_id = command.get("environment_id")
        if (
            isinstance(environment_id, str)
            and environment_id in coverage_python_runtime.SDK_CHILDREN
        ):
            child_environment, process_argv = coverage_python_runtime.launch_child(
                state.root, environment_id, process_argv, child_environment
            )
        if argv and argv[0] == "dotnet":
            if state.dotnet_host is None:
                raise coverage_dotnet_build.DotnetBuildError("the activated dotnet host is absent")
            process_argv = coverage_environment.require_dotnet_process_argv(argv, state.dotnet_host)
        wrapped = coverage_python_core.wrapped_argv(state.root, command_id, process_argv)
        if command_id in {"dotnet_restore_locked", "dotnet_build_release"}:
            return argv, coverage_dotnet_build.capture_command(
                state.root, command, state.environment, process_argv
            )
        if wrapped == process_argv:
            return argv, execution_resources.run_forwarded(
                process_argv, cwd=state.root, env=child_environment, log_stem=stem
            )
        result = coverage_python_core.run_child(
            wrapped, state.root, child_environment, log_stem=stem
        )
        _observe_child_stderr(state, str(command_id), True, result.stderr)
        return argv, result.returncode
    finally:
        process_environment.remove_per_run_triton_cache(triton_cache)


def _observe_child_stderr(
    state: _RunState,
    command_id: str,
    python_core: bool,
    remaining: bytes | None,
) -> None:
    if remaining:
        sys.stderr.buffer.write(remaining)
        sys.stderr.buffer.flush()
    if python_core:
        record, _remaining = coverage_python_core.observation(remaining or b"", command_id)
        state.python_core_observations[command_id] = record


def _mark_fresh_collection(state: _RunState, command_id: object) -> None:
    """Record that a fresh-only raw may now exist, so a failed round disposes of it."""

    if command_id == "rust_llvm_cov_json":
        state.rust_collection_started = True
    if command_id == coverage_artifacts.PYTHON_CANONICAL_SUITE_COMMAND_ID:
        state.canonical_suite_collection_started = True
    if command_id == coverage_artifacts.CPP_COLLECTION_COMMAND_ID:
        state.cpp_collection_started = True
    if command_id == coverage_julia.JULIA_COLLECTION_COMMAND_ID:
        state.julia_collection_started = True
    if command_id == coverage_julia_bridge.BRIDGE_COMMAND_IDS[-1]:
        state.julia_bridge_collection_started = True


def _cpp_environment(
    root: Path, decision: Mapping[str, object], cpp_active: bool
) -> coverage_cpp_environment.CppCoverageEnvironment | None:
    """Activate the closed C++ child; its attested PATH also serves the closed-child controls."""

    if not cpp_active:
        return None
    activated = coverage_cpp_environment.activate_cpp_environment(root, os.environ)
    toolchain = cast(Mapping[str, object], decision["toolchain"]).get("cpp")
    if not isinstance(toolchain, dict):
        raise CoverageError("COV001_INVALID_INPUT", "toolchain.cpp is absent")
    coverage_cpp_environment.require_toolchain(activated.host, toolchain)
    return activated


def _active_commands(
    execution: Mapping[str, object],
    engines: Sequence[str],
    rust_active: bool,
    cpp_active: bool,
    *,
    diagnostics_active: bool = False,
) -> tuple[Mapping[str, object], ...]:
    try:
        commands = coverage_cpp_input.with_cpp_commands(
            coverage_rust_input.active_commands(execution, engines, rust_active),
            execution,
            cpp_active,
            multi_engine="cpp_kokkos" in engines,
            diagnostics_active=diagnostics_active,
        )
        return coverage_julia_input.with_julia_commands(commands, execution, engines)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError(error.rule_id, str(error)) from error


def record_dotnet_exit(state: _RunState, command: Mapping[str, object], observed_exit: int) -> None:
    identifier = cast(str, command["id"])
    key = {"dotnet_restore_locked": "restore", "dotnet_build_release": "build"}.get(identifier)
    if identifier.startswith("dotnet_coverlet_"):
        key = "test"
    final_test = identifier == "dotnet_coverlet_tensorpack_json"
    if key is not None and (
        key != "test" or observed_exit != command["expected_exit"] or final_test
    ):
        coverage_failure.record_exit(state.root, key, observed_exit)
        state.failure_exits[key] = observed_exit
