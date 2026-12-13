"""Exact outer-runner lifecycle for protected COV-001 coverage commands."""

from __future__ import annotations

import importlib
import os
import subprocess as _subprocess
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import cast

from kamerton_build import dotnet_stamp, shared_tools

from ..coverage_core import coverage_architecture, coverage_artifacts
from ..coverage_core.coverage_gate import (
    CoverageError,
    canonical_json_bytes,
    coverage_input,
    load_coverage_decision,
    require_command_exit,
    write_canonical_json,
)
from ..coverage_cpp import coverage_cpp_input
from ..coverage_dotnet import coverage_dotnet, coverage_dotnet_build
from ..coverage_evidence import coverage_observations
from ..coverage_evidence.coverage_evidence import load_integrity_receipt
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_julia import coverage_julia_input
from ..coverage_rust import (
    coverage_rust,
    coverage_rust_environment,
    coverage_rust_input,
    coverage_rust_lifecycle,
)
from ..coverage_rust import coverage_rust_mutation_runtime as rust_mutation_runtime
from ..gate_registry import load_engine_ids, load_json_object
from . import (
    coverage_environment,
    coverage_environment_hosts,
    coverage_execution_commands,
    coverage_execution_parallel,
    coverage_failure,
    coverage_outer,
)

_ENVIRONMENT_OWNERS = coverage_execution_commands._ENVIRONMENT_OWNERS
_RunState = coverage_execution_commands._RunState
_before_cpp_command = coverage_execution_commands._before_cpp_command
_clear_regular = coverage_execution_commands._clear_regular
_launch_cpp_command = coverage_execution_commands._launch_cpp_command
_base_environment = coverage_execution_commands._base_environment
_bound_input = coverage_execution_commands.bound_input
_updated_binding = coverage_execution_commands.updated_binding
_initialize_dotnet_round = coverage_execution_commands.initialize_dotnet_round
_stage_test_git_executable = coverage_execution_commands.stage_test_git_executable
_mark_fresh_collection = coverage_execution_commands._mark_fresh_collection
CoveragePaths = coverage_execution_commands.CoveragePaths
UnimplementedEnvironmentError = coverage_execution_commands.UnimplementedEnvironmentError
default_coverage_paths = coverage_execution_commands.default_coverage_paths
require_runner_environment = coverage_execution_commands.require_runner_environment
# The .NET build capture keeps this subprocess seam; launches use execution_resources.
subprocess = _subprocess
coverage_cpp = coverage_execution_commands.coverage_cpp

finalize_outer_observation = coverage_outer.finalize_outer_observation
raw_coverage_binding = coverage_outer.raw_coverage_binding

_DOTNET_COVERLET_FIRST = "dotnet_coverlet_data_types_json"
_DOTNET_COVERLET_FINAL = "dotnet_coverlet_tensorpack_json"
_DOTNET_RUNNER_ENGINES = ("dotnet_educational", "dotnet_optimized")


def _dotnet_stamp_git(root: Path) -> Path:
    return Path(coverage_environment_hosts.selected_test_executable(root, "git")).resolve(
        strict=True
    )


def validate_execution_prerequisites(
    root: Path, input_sha256: str, digests: Mapping[str, object]
) -> None:
    census = load_json_object(root / "build/coverage/census.json")
    if census.get("coverage_input_sha256") != input_sha256 or canonical_json_bytes(
        census.get("input_digests")
    ) != canonical_json_bytes(dict(digests)):
        raise CoverageError("COV001_STALE_INTEGRITY_RECEIPT", "census input differs")
    for name, kind in (("check-tests.json", "check"), ("mutate-checkers.json", "mutation")):
        load_integrity_receipt(
            root / "build/quality" / name,
            kind=kind,
            repository_root=root,
        )


def execution_receipt(
    input_sha256: str,
    observations: Sequence[Mapping[str, object]],
    raw_binding: Mapping[str, object] | None = None,
    lifecycle: Mapping[str, object] | None = None,
    architecture_binding: coverage_architecture.ArchitectureBinding | None = None,
) -> Mapping[str, object]:
    receipt: dict[str, object] = {
        "commands": list(observations),
        "coverage_input_sha256": input_sha256,
        "status": "passed",
    }
    if raw_binding is not None:
        receipt["raw_coverage"] = dict(raw_binding)
    if lifecycle is not None:
        receipt["dotnet_lifecycle"] = dict(lifecycle)
    if architecture_binding is not None:
        receipt["architecture_conformance"] = architecture_binding.receipt_document()
    return receipt


def _state_receipt(state: _RunState) -> Mapping[str, object]:
    input_sha256, _digests = _bound_input(state.bound)
    return {
        **execution_receipt(
            input_sha256,
            state.observations,
            state.raw_binding,
            state.lifecycle,
            state.architecture_binding,
        ),
        "test_reuse_context": state.test_reuse_context,
    }


def _complete_build(state: _RunState) -> None:
    coverage_dotnet_build.require_restore_equal(
        state.restore_files,
        coverage_dotnet_build.restore_snapshot(state.root),
    )
    coverage_dotnet.verify_coverlet_toolchain(state.root)
    artifacts = coverage_dotnet_build.consumed_identities(state.root)
    if state.runtime_attestation is None:
        raise coverage_dotnet_build.DotnetBuildError("the runtime attestation was skipped")
    receipt = coverage_dotnet_build.build_receipt_document(
        coverage_dotnet_build.BuildReceiptInputs(
            state.prebuild_sha256,
            state.build_commands,
            state.build_exits,
            artifacts,
            len(state.restore_files),
            state.runtime_attestation,
            state.dotnet_host.local_document() if state.dotnet_host is not None else {},
        )
    )
    coverage_dotnet_build.write_build_receipt(state.root, receipt)
    current_sha, digests, _production, _tests = coverage_input(
        state.root, state.paths, architecture_binding=state.architecture_binding
    )
    state.bound = current_sha, digests
    if state.dotnet_build_trees:
        dotnet_stamp.after_coverage_build(
            state.root, state.dotnet_build_trees, _dotnet_stamp_git(state.root)
        )


def _post_collection(state: _RunState) -> None:
    coverage_dotnet_build.require_restore_equal(
        state.restore_files,
        coverage_dotnet_build.restore_snapshot(state.root),
    )
    coverage_dotnet.verify_coverlet_toolchain(state.root)
    current_sha, digests, _production, _tests = coverage_input(
        state.root, state.paths, architecture_binding=state.architecture_binding
    )
    coverage_dotnet_build.require_post_bind_equal(_bound_input(state.bound), (current_sha, digests))
    state.lifecycle = coverage_artifacts.dotnet_lifecycle_verdicts()


def require_runner_environments(
    execution: Mapping[str, object], commands: Sequence[Mapping[str, object]], *, closed: bool
) -> None:
    coverage_execution_commands.require_runner_environments(
        execution, commands, closed=closed, require_environment=require_runner_environment
    )


def _dotnet_pair_active(engines: Sequence[str]) -> bool:
    try:
        return coverage_artifacts.dotnet_pair_active(engines)
    except coverage_artifacts.CoverageArtifactError as error:
        raise CoverageError(error.rule_id, str(error)) from error


def _registered_architecture_binding(
    root: Path, engines: Sequence[str]
) -> coverage_architecture.ArchitectureBinding | None:
    if not engines:
        return None
    try:
        return coverage_architecture.resolve_architecture_binding(root, engines)
    except coverage_dotnet_build.DotnetBuildError as error:
        raise CoverageError(error.rule_id, str(error)) from error


def _prepare_environment(
    root: Path,
    *,
    runner_environment: Mapping[str, str] | None = None,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> tuple[_RunState, tuple[Mapping[str, object], ...]]:
    runner = os.environ if runner_environment is None else runner_environment
    paths = default_coverage_paths(root)
    decision = load_coverage_decision(paths)
    execution = cast(Mapping[str, object], decision["execution"])
    engines = load_engine_ids(paths.engine_registry_path)
    dotnet_active = _dotnet_pair_active(engines)
    components = coverage_rust_input.load_component_ids(root, paths.quality_registry_path)
    rust_active = coverage_rust_input.is_active(components)
    cpp_active = coverage_cpp_input.is_active(components)
    commands = coverage_execution_commands._active_commands(
        execution,
        engines,
        rust_active,
        cpp_active,
        diagnostics_active="hardware_limits_native" in components,
    )
    require_runner_environments(execution, commands, closed=dotnet_active)
    julia_active = coverage_julia_input.is_active(engines)
    cpp_environment = _cpp_environment(root, decision, cpp_active or julia_active)
    environment: Mapping[str, str]
    host: coverage_environment.DotnetHost | None = None
    rust_environment = None
    if rust_active:
        cargo_home = runner.get("CARGO_HOME")
        rustup_home = runner.get("RUSTUP_HOME")
        if not cargo_home or not rustup_home:
            raise coverage_rust_environment.RustEnvironmentError(
                "CARGO_HOME and RUSTUP_HOME are required"
            )
        rust_environment = coverage_rust_environment.activate_rust_environment(
            root,
            runner,
            Path(cargo_home),
            Path(rustup_home),
            selected_engines=scope.rust_engines,
        )
    if dotnet_active:
        host = coverage_environment.resolve_dotnet_host(runner)
        coverage_environment.reject_caller_overrides(runner)
        activated = coverage_environment.activate_dotnet_environment(root, execution, runner, host)
        if rust_environment is not None:
            rust_mutation_runtime.stage_runner_environment(root, runner, rust_environment)
        _stage_test_git_executable(root, runner, rust_environment)
        environment = activated.child
        coverage_dotnet_build.stage_coverlet(root, execution, activated.global_packages)
    else:
        environment = _base_environment(execution)
    architecture_binding = _registered_architecture_binding(root, engines)
    if julia_active:
        # The shared package depot through the work folder's locator, never runner-chosen depots.
        runner = {**runner, "JULIA_DEPOT_PATH": shared_tools.julia_depot_path(root)}
    julia_host, julia_environment = coverage_julia_input._julia_environment(
        root, environment, julia_active, runner_environment=runner
    )
    state = _RunState(
        root,
        paths,
        environment,
        dotnet_active,
        architecture_binding=architecture_binding,
        dotnet_host=host,
        rust_active=rust_active,
        rust_environment=rust_environment,
        rust_selected_engines=scope.rust_engines,
        canonical_suite_active=coverage_rust_input.canonical_suite_active(commands),
        cpp_active=cpp_active,
        cpp_environment=cpp_environment,
        julia_active=julia_active,
        julia_host=julia_host,
        julia_environment=julia_environment,
    )
    return state, commands


def _bind_run_input(state: _RunState) -> None:
    """Collector-specific census binding follows mandatory environment admission."""
    if state.dotnet_active:
        state.prebuild_sha256, _digests, _production, _tests = coverage_input(
            state.root, state.paths, prebuild=True, architecture_binding=state.architecture_binding
        )
    elif state.architecture_binding is not None:
        current_sha, digests, _production, _tests = coverage_input(
            state.root, state.paths, architecture_binding=state.architecture_binding
        )
        state.bound = current_sha, digests
    else:
        current_sha, digests, _production, _tests = coverage_input(state.root, state.paths)
        state.bound = current_sha, digests


def _prepare_run(
    root: Path,
    *,
    runner_environment: Mapping[str, str] | None = None,
    admitted: Callable[[], None] | None = None,
) -> tuple[_RunState, tuple[Mapping[str, object], ...]]:
    state, commands = _prepare_environment(root, runner_environment=runner_environment)
    if admitted is not None:
        admitted()
    _bind_run_input(state)
    return state, commands


def _before_command(state: _RunState, command: Mapping[str, object], *, final: bool) -> None:
    command_id = command.get("id")
    if command_id == "dotnet_build_release":
        # The forced Release build replaces the ordinary deployment. Clear every
        # launch artifact as well as the coverage census paths before MSBuild can run.
        state.dotnet_build_trees, deployment = dotnet_stamp.before_coverage_build(
            state.root, _DOTNET_RUNNER_ENGINES, _dotnet_stamp_git(state.root)
        )
        _clear_regular((*coverage_dotnet_build.consumed_paths(state.root), *deployment))
    if command_id == "python_coverage_erase":
        validate_execution_prerequisites(state.root, *_bound_input(state.bound))
    if command_id == _DOTNET_COVERLET_FIRST:
        coverage_dotnet_build.require_raw_absent(state.root / coverage_artifacts.DOTNET_RAW_PATH)
        coverage_dotnet.verify_coverlet_toolchain(state.root)
    if command_id == "rust_llvm_cov_json":
        coverage_rust.require_raw_absent(state.root)
    if command_id == coverage_artifacts.PYTHON_CANONICAL_SUITE_COMMAND_ID:
        coverage_outer.require_canonical_suite_raw_absent(state.root)
    _before_cpp_command(state.root, command_id)
    coverage_julia_input._before_julia_command(state.root, command_id)
    if final:
        coverage_observations.validate_reuse_context(
            state.test_reuse_context,
            coverage_observations.current_reuse_context(
                state.root, child_environment=state.environment
            ),
        )
        if (
            state.raw_binding is None
            or raw_coverage_binding(
                state.root,
                state.dotnet_active,
                state.rust_active,
                state.canonical_suite_active,
                tuple(
                    name
                    for name, active in (("cpp", state.cpp_active), ("julia", state.julia_active))
                    if active
                ),
            )
            != state.raw_binding
        ):
            raise CoverageError("COV001_TAMPERED_RAW", "coverage JSON changed before verify")
        write_canonical_json(
            state.root / "build/coverage/execution-observations.json",
            _state_receipt(state),
        )


def _launch_command(state: _RunState, command: Mapping[str, object]) -> tuple[tuple[str, ...], int]:
    return coverage_execution_commands.launch_command(
        state,
        command,
        require_environment=require_runner_environment,
        launch_cpp=_launch_cpp_command,
    )


def _after_command(
    state: _RunState,
    command: Mapping[str, object],
    observed_exit: int,
    *,
    final: bool,
) -> None:
    command_id = command.get("id")
    require_command_exit(cast(str, command_id), observed_exit, cast(int, command["expected_exit"]))
    if command_id == "dotnet_restore_locked":
        state.restore_files = coverage_dotnet_build.restore_snapshot(state.root)
        coverage_dotnet.verify_coverlet_toolchain(state.root)
    elif command_id == "dotnet_build_release":
        _complete_build(state)
    if command_id == _DOTNET_COVERLET_FINAL:
        _post_collection(state)
    if final:
        input_sha256, _digests = _bound_input(state.bound)
        finalize_outer_observation(state.root, input_sha256, command, observed_exit)
        if state.dotnet_active:
            raw = state.root / coverage_artifacts.DOTNET_RAW_PATH
            if raw.is_symlink() or not raw.is_file():
                raise coverage_dotnet_build.DotnetStaleRawError(
                    "the published Coverlet output is not regular"
                )
            coverage_failure.clear_successful_round(state.root)


def _prepare_command(state: _RunState, command: Mapping[str, object], final: bool) -> None:
    _before_command(state, command, final=final)
    _mark_fresh_collection(state, command.get("id"))


def _finish_command(
    state: _RunState, command: Mapping[str, object], observed_exit: int, final: bool
) -> None:
    if command["id"] in {"dotnet_restore_locked", "dotnet_build_release"}:
        state.build_commands.append(command)
        state.build_exits.append(observed_exit)
    coverage_execution_commands.record_dotnet_exit(state, command, observed_exit)
    _after_command(state, command, observed_exit, final=final)


def _bind_command(state: _RunState, command: Mapping[str, object]) -> None:
    state.raw_binding = _updated_binding(state.root, command["id"], state.raw_binding)


def _run_execute_locked(
    root: Path,
    *,
    observe: Callable[[Sequence[Mapping[str, object]]], None] | None = None,
    preflight: Callable[[str], None] | None = None,
    log_directory: Path | None = None,
    fail_fast: bool = False,
) -> int:
    def admitted() -> None:
        assert preflight is not None
        preflight("source_runtime_admitted")
        preflight("coverage_round_recovery")
        coverage_failure.recover_round(root)
        preflight("coverage_input_binding")

    if preflight is None:
        coverage_failure.recover_round(root)
    else:
        preflight("source_runtime_admission")
    state, commands = (
        _prepare_run(root) if preflight is None else _prepare_run(root, admitted=admitted)
    )
    if preflight is not None:
        preflight("coverage_reuse_context")
    state.test_reuse_context = coverage_observations.current_reuse_context(
        root, child_environment=state.environment
    )
    try:
        if preflight is not None:
            preflight("coverage_round_initialization")
        if state.dotnet_active:
            _initialize_dotnet_round(state, commands)
        if preflight is not None:
            preflight("coverage_collection")
        callbacks = coverage_execution_parallel.Callbacks(
            _prepare_command, _launch_command, _finish_command, _bind_command
        )
        state.fail_fast = fail_fast
        errors = coverage_execution_parallel.collect_independent_commands(
            state, commands, callbacks=callbacks, log_directory=log_directory
        )
        if errors:
            write_canonical_json(
                root / "build/coverage/runner-observations.json",
                {
                    "commands": state.observations,
                    "status": "failed",
                    "coverage_input_sha256": state.bound[0] if state.bound is not None else None,
                    "prebuild_input_sha256": state.prebuild_sha256,
                },
            )
            raise errors[0]
        coverage_observations.validate_reuse_context(
            state.test_reuse_context,
            coverage_observations.current_reuse_context(root, child_environment=state.environment),
        )
        write_canonical_json(
            root / "build/coverage/runner-observations.json",
            _state_receipt(state),
        )
    except BaseException as error:
        coverage_rust_lifecycle.quarantine_after_failure(state, error)
        raise
    finally:
        if observe is not None:
            observe(tuple(dict(row) for row in state.observations))
    return 0


def run_execute(root: Path) -> int:
    importlib.import_module(
        "kamerton_quality.coverage_evidence.coverage_parts_annex"
    ).refuse_full_run_annex(root)
    with coverage_outer.outer_run_lock(root):
        return _run_execute_locked(root)


_cpp_environment = coverage_execution_commands._cpp_environment
