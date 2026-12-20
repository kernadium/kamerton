"""Inactive-until-registration Julia followers for the existing COV-001 lifecycle."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import rfc8785
from kamerton_build import gpu_authority, process_environment, shared_tools

from ..coverage_core.coverage_source import CoverageContribution, counts_document
from ..coverage_cpp import coverage_cpp
from ..coverage_evidence.coverage_raw_bindings import (
    CoverageArtifactError,
    authenticated_source_environment,
    sha256_bytes,
)
from ..coverage_execution import coverage_environment
from ..execution_resources import run_forwarded
from ..gate_registry import load_json_object
from ..source_ownership.source_ownership import SourceOwnershipError, load_source_ownership
from . import coverage_julia as julia
from . import coverage_julia_bridge as bridge

if TYPE_CHECKING:
    from ..coverage_execution.coverage_execution_commands import _RunState

JULIA_ENVIRONMENT_ID = "julia_native_coverage_child"
JULIA_ROCM_LINE_COMMAND = "julia_reactant_line_coverage"
_JULIA_COVERAGE_INPUTS = (
    "Manifest.toml",
    "Project.toml",
    "bin/kamerton-engine-julia.in",
    "environments/quality/Manifest.toml",
    "environments/quality/Project.toml",
    "environments/reactant/LocalPreferences.toml",
    "environments/reactant/Manifest.toml",
    "environments/reactant/Project.toml",
)
_TEST_ROOT = f"{julia.JULIA_ROOT}/test"
_LINE_ENTRIES = {
    "julia_shared_line_coverage": f"{_TEST_ROOT}/shared_runtests.jl",
    "julia_reactant_host_line_coverage": f"{_TEST_ROOT}/reactant_host_runtests.jl",
    JULIA_ROCM_LINE_COMMAND: f"{_TEST_ROOT}/reactant/rocm_runtests.jl",
    "julia_cpu_blas_line_coverage": f"{_TEST_ROOT}/calibrated/cpu_enzyme_runtests.jl",
    "julia_reactant_cpu_line_coverage": f"{_TEST_ROOT}/reactant/runtests.jl",
}
JULIA_LINE_COMMAND_IDS = tuple(_LINE_ENTRIES)
JULIA_NATIVE_COMMAND_IDS = (
    "julia_coverage_clean",
    *JULIA_LINE_COMMAND_IDS,
    julia.JULIA_COLLECTION_COMMAND_ID,
)
JULIA_COMMAND_IDS = (
    *bridge.BRIDGE_COMMAND_IDS[:2],
    *JULIA_NATIVE_COMMAND_IDS,
    *bridge.BRIDGE_COMMAND_IDS[2:],
)
JULIA_NATIVE_PROCESS_COMMAND_IDS = frozenset(JULIA_NATIVE_COMMAND_IDS)
JULIA_BRIDGE_CLI_INPUT = f"julia_reactant_bridge={bridge.BRIDGE_RAW_PATH}"
_COMMAND_FIELDS = frozenset(
    {"activation_quality_component_id", "argv", "environment_id", "expected_exit", "id", "phase"}
)


@dataclass(frozen=True, slots=True)
class JuliaVerificationInput:
    repository_root: Path
    raw_path: Path | None
    source_ownership_path: Path
    engine_ids: Sequence[str]
    digests: Mapping[str, object]
    bridge_raw_path: Path | None = None
    bridge_policy: Mapping[str, object] | None = None
    bridge_toolchain: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class JuliaCollectedReports:
    native: julia.JuliaCoverageReport
    bridge_raw: bytes
    bridge: coverage_cpp.CppCoverageReport
    bridge_unit: str
    bridge_tools: Mapping[str, str]


_REACTANT_COVERAGE_ROUTES = {
    _LINE_ENTRIES["julia_cpu_blas_line_coverage"]: "cpu",
    _LINE_ENTRIES["julia_reactant_cpu_line_coverage"]: "cpu",
    _LINE_ENTRIES[JULIA_ROCM_LINE_COMMAND]: "rocm",
}


def is_active(engine_ids: Sequence[str]) -> bool:
    return "julia" in engine_ids


def verification_input(
    root: Path,
    ownership_path: Path,
    engine_ids: Sequence[str],
    digests: Mapping[str, object],
    decision: Mapping[str, object],
) -> JuliaVerificationInput:
    if not is_active(engine_ids):
        return JuliaVerificationInput(root, None, ownership_path, engine_ids, digests)
    denominator, toolchain = decision.get("denominator"), decision.get("toolchain")
    julia_policy = denominator.get("julia") if isinstance(denominator, dict) else None
    policy = julia_policy.get("llvm_bridge") if isinstance(julia_policy, dict) else None
    pins = toolchain.get("cpp") if isinstance(toolchain, dict) else None
    if not isinstance(policy, dict) or not isinstance(pins, dict):
        raise CoverageArtifactError("active Julia bridge policy/toolchain is absent")
    return JuliaVerificationInput(
        root,
        root / julia.JULIA_RAW_PATH,
        ownership_path,
        engine_ids,
        digests,
        root / bridge.BRIDGE_RAW_PATH,
        policy,
        pins,
    )


def admitted_commands(execution: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    rows = execution.get("admitted_language_commands")
    selected = [
        row
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict) and row.get("activation_quality_component_id") == "julia"
    ]
    if execution.get("shell") is not False or len(selected) != len(JULIA_COMMAND_IDS):
        raise CoverageArtifactError("active Julia coverage command denominator differs")
    commands: list[Mapping[str, object]] = []
    for row, command_id in zip(selected, JULIA_COMMAND_IDS, strict=True):
        argv = row.get("argv")
        export = command_id == bridge.BRIDGE_COMMAND_IDS[-1]
        fields = _COMMAND_FIELDS | ({"stdout_path"} if export else set())
        environment_id = (
            bridge.BRIDGE_ENVIRONMENT_ID
            if command_id in bridge.BRIDGE_COMMAND_IDS
            else JULIA_ENVIRONMENT_ID
        )
        if (
            set(row) != fields
            or row.get("id") != command_id
            or row.get("environment_id") != environment_id
            or row.get("expected_exit") != 0
            or row.get("phase") != "before_verify"
            or not isinstance(argv, list)
            or not argv
            or not all(isinstance(value, str) and value for value in argv)
            or (command_id in _LINE_ENTRIES and argv[-1] != _LINE_ENTRIES[command_id])
            or (export and row.get("stdout_path") != bridge.BRIDGE_RAW_PATH)
        ):
            raise CoverageArtifactError(f"active Julia coverage command differs: {command_id}")
        commands.append(
            {key: value for key, value in row.items() if key != "activation_quality_component_id"}
        )
    return tuple(commands)


def with_julia_commands(
    commands: Sequence[Mapping[str, object]],
    execution: Mapping[str, object],
    engine_ids: Sequence[str],
) -> tuple[Mapping[str, object], ...]:
    if not is_active(engine_ids):
        return tuple(commands)
    verify = dict(commands[-1]) if commands else {}
    argv = verify.get("argv")
    if (
        not isinstance(argv, list)
        or "--output-root" not in argv
        or any(
            isinstance(value, str) and value.startswith(("julia=", "julia_reactant_bridge="))
            for value in argv
        )
    ):
        raise CoverageArtifactError("coverage verify Julia input differs")
    marker = argv.index("--output-root")
    verify["argv"] = [
        *argv[:marker],
        "--input",
        julia.JULIA_CLI_INPUT,
        "--input",
        JULIA_BRIDGE_CLI_INPUT,
        *argv[marker:],
    ]
    return (*commands[:-1], *admitted_commands(execution), verify)


def expected_cli_inputs(base: Sequence[str], engine_ids: Sequence[str]) -> tuple[str, ...]:
    return (
        (*base, julia.JULIA_CLI_INPUT, JULIA_BRIDGE_CLI_INPUT)
        if is_active(engine_ids)
        else tuple(base)
    )


def build_census(request: JuliaVerificationInput) -> julia.JuliaCoverageCensus:
    try:
        ownership = load_source_ownership(request.source_ownership_path, request.engine_ids)
        return julia.build_julia_census(request.repository_root, ownership)
    except julia.JuliaCoverageError:
        raise
    except (OSError, SourceOwnershipError, ValueError) as error:
        raise julia.JuliaMissingSourceError(str(error)) from error


def _identity(root: Path, relative: str) -> Mapping[str, object]:
    path = root / relative
    if path.is_symlink() or not path.is_file() or path.resolve() != root.resolve() / relative:
        raise julia.JuliaPathError(f"Julia coverage input is not regular: {relative}")
    content = path.read_bytes()
    return {"byte_count": len(content), "path": relative, "sha256": sha256_bytes(content)}


def input_fields(
    root: Path, census: julia.JuliaCoverageCensus, bridge_census: coverage_cpp.CppCoverageCensus
) -> Mapping[str, object]:
    return {
        **julia.input_fields(census),
        **bridge.input_fields(root, bridge_census),
        "julia_coverage_input_files": tuple(
            _identity(root, f"{julia.JULIA_ROOT}/{path}") for path in _JULIA_COVERAGE_INPUTS
        ),
        "julia_coverage_nonreportable_manifest": _identity(root, julia.JULIA_NONREPORTABLE_PATH),
    }


def registered_input_fields(
    root: Path, ownership_path: Path, engine_ids: Sequence[str]
) -> Mapping[str, object]:
    request = JuliaVerificationInput(root, None, ownership_path, engine_ids, {})
    return input_fields(root, build_census(request), build_bridge_census(request))


def build_bridge_census(request: JuliaVerificationInput) -> coverage_cpp.CppCoverageCensus:
    ownership = load_source_ownership(request.source_ownership_path, request.engine_ids)
    return bridge.build_census(request.repository_root, ownership)


def load_raw_report(
    request: JuliaVerificationInput,
) -> tuple[bytes | None, JuliaCollectedReports | None]:
    active = is_active(request.engine_ids)
    if not active:
        if request.raw_path is not None or request.bridge_raw_path is not None:
            raise julia.JuliaCoverageError("Julia raw supplied before registration")
        return None, None
    if request.raw_path != request.repository_root / julia.JULIA_RAW_PATH:
        raise julia.JuliaPathError("Julia raw path differs")
    if request.bridge_raw_path != request.repository_root / bridge.BRIDGE_RAW_PATH:
        raise julia.JuliaPathError("Julia bridge raw path differs")
    unit = bridge.declared_unit(request.bridge_policy)
    census = build_census(request)
    bridge_census = build_bridge_census(request)
    for key, value in input_fields(request.repository_root, census, bridge_census).items():
        if rfc8785.dumps(cast(Any, request.digests.get(key))) != rfc8785.dumps(cast(Any, value)):
            raise julia.JuliaCoverageError(f"Julia bound source/input changed: {key}")
    raw, native = julia.load_lcov_report(request.raw_path, census, request.repository_root)
    bridge_raw, bridge_report = coverage_cpp.load_llvm_report(
        request.bridge_raw_path, bridge_census, request.repository_root
    )
    return raw, JuliaCollectedReports(
        native,
        bridge_raw,
        bridge_report,
        unit,
        bridge.observed_tools(request.repository_root, request.bridge_toolchain),
    )


def coverage_contributions(
    report: JuliaCollectedReports | None, engine_ids: Sequence[str]
) -> tuple[CoverageContribution, ...]:
    if report is None:
        return ()
    native = julia.project_julia_coverage(report.native, engine_ids)
    llvm = bridge.contribution(report.bridge, report.bridge_unit, engine_ids)
    counts = native.counts + llvm.counts
    return (
        CoverageContribution(
            "julia",
            counts,
            {
                engine: native.engine_counts[engine] + llvm.engine_counts[engine]
                for engine in engine_ids
            },
            tuple(sorted((*native.files, *llvm.files), key=lambda row: str(row["path"]))),
            (*native.owners, *llvm.owners),
            True,
            {"counts": counts_document(counts), "language_id": "julia"},
        ),
    )


def with_raw_report_identity(
    identities: Mapping[str, object], raw: bytes | None, report: JuliaCollectedReports | None
) -> Mapping[str, object]:
    if raw is None and report is None:
        return identities
    if raw is None or report is None:
        raise CoverageArtifactError("partial Julia native LCOV identity")
    return {
        **identities,
        "julia": {
            "adapter_version": report.native.adapter_version,
            "path": julia.JULIA_RAW_PATH,
            "raw_sha256": sha256_bytes(raw),
            "retained_name": julia.JULIA_RETAINED_NAME,
            "semantic_sha256": sha256_bytes(julia.semantic_lcov_report(report.native)),
            "limitation": dict(julia.JULIA_LINE_LIMITATION),
        },
        "julia_reactant_bridge": bridge.raw_identity(
            report.bridge_raw, report.bridge, report.bridge_unit, report.bridge_tools
        ),
    }


def replay_retained(
    directory: Path, request: JuliaVerificationInput, report: JuliaCollectedReports
) -> None:
    _, native = julia.load_lcov_report(
        directory / julia.JULIA_RETAINED_NAME, build_census(request), request.repository_root
    )
    _, llvm = coverage_cpp.load_llvm_report(
        directory / bridge.BRIDGE_RETAINED_NAME,
        build_bridge_census(request),
        request.repository_root,
    )
    if julia.semantic_lcov_report(native) != julia.semantic_lcov_report(
        report.native
    ) or coverage_cpp.semantic_llvm_report(llvm) != coverage_cpp.semantic_llvm_report(
        report.bridge
    ):
        raise CoverageArtifactError("retained Julia/bridge semantics differ from replay")


def require_raw_absent(root: Path) -> None:
    path = root / julia.JULIA_RAW_PATH
    if path.exists() or path.is_symlink():
        raise julia.JuliaCoverageError("Julia raw LCOV already exists before collection")


def _before_julia_command(root: Path, command_id: object) -> None:
    if command_id == bridge.BRIDGE_COMMAND_IDS[0]:
        require_raw_absent(root)
        bridge.require_raw_absent(root)
        bridge.clear_stale_profiles(root)
    if command_id == JULIA_NATIVE_COMMAND_IDS[0]:
        require_raw_absent(root)
    if command_id == bridge.BRIDGE_COMMAND_IDS[-1]:
        bridge.require_raw_absent(root)


def _julia_environment(
    root: Path, closed: Mapping[str, str], active: bool, *, runner_environment: Mapping[str, str]
) -> tuple[Path | None, Mapping[str, str] | None]:
    if not active:
        return None, None
    source = authenticated_source_environment(root, runner_environment)
    return coverage_environment.julia_native_child(closed, {**runner_environment, **source})


def _resolve_depot_setting(value: str) -> str:
    return os.pathsep.join(
        Path(path).resolve(strict=True).as_posix() for path in value.split(os.pathsep)
    )


def _julia_route_environment(
    root: Path, argv: tuple[str, ...], environment: Mapping[str, str]
) -> Mapping[str, str]:
    """Bind the registered entry to its backend and compile depot; other commands keep theirs."""
    route = _REACTANT_COVERAGE_ROUTES.get(argv[-1])
    if route is None:
        return environment
    selected = {
        **environment,
        "JULIA_DEPOT_PATH": _resolve_depot_setting(
            shared_tools.julia_depot_path(root, reactant_route=route)
        ),
        "KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND": route,
    }
    if route == "cpu":
        selected.update(
            gpu_authority.HIDDEN_DEVICES, REACTANT_GPU="none", REACTANT_GPU_VERSION="none"
        )
    return selected


def _julia_build_candidates(component: Mapping[str, object], route: str) -> tuple[object, str]:
    if route == "cpu":
        development = component.get("development")
        standalone = (
            development.get("standalone_cpu_gates") if isinstance(development, dict) else None
        )
        return standalone.get("build") if isinstance(standalone, dict) else None, "build-cpu"
    gates = component.get("gates")
    return gates.get("build") if isinstance(gates, dict) else None, "build"


def _registered_julia_build_row(quality_registry_path: Path, route: str) -> tuple[str, ...]:
    """Read the registered CPU or ROCm Julia quality.jl build row directly from the registry."""
    if route not in shared_tools.JULIA_REACTANT_ROUTES:
        raise ValueError(f"unknown Julia coverage precompile route: {route}")
    components = load_json_object(quality_registry_path).get("components")
    rows = [
        row
        for row in (components if isinstance(components, list) else [])
        if isinstance(row, dict) and row.get("component_id") == "julia"
    ]
    if len(rows) != 1:
        raise CoverageArtifactError("registered julia quality component is absent")
    candidates, expected_gate = _julia_build_candidates(rows[0], route)
    matched = [
        tuple(command)
        for command in (candidates if isinstance(candidates, list) else [])
        if isinstance(command, list)
        and all(isinstance(token, str) and token for token in command)
        and tuple(command[-2:]) == (f"{julia.JULIA_ROOT}/quality.jl", expected_gate)
    ]
    if len(matched) != 1:
        raise CoverageArtifactError(
            f"registered julia {route} precompile command is missing or ambiguous"
        )
    return matched[0]


def _julia_precompile_launch(
    root: Path,
    quality_registry_path: Path,
    host: Path,
    route: str,
    environment: Mapping[str, str],
) -> tuple[tuple[str, ...], Mapping[str, str]]:
    """Build the closed launch argv and env from the registered build row and julia_row_inputs."""
    row = _registered_julia_build_row(quality_registry_path, route)
    parsed = process_environment.parse_env_prefix(row)
    if not parsed.command or parsed.command[0] != "julia":
        raise CoverageArtifactError("registered julia precompile command does not invoke julia")
    stripped = (*gpu_authority.HIDDEN_DEVICES, shared_tools.JULIA_ROCM_DEPOT_SETTING, *parsed.unset)
    selected = {name: value for name, value in environment.items() if name not in stripped}
    selected.update(parsed.assignments)
    for name, value in shared_tools.julia_row_inputs(root, row).items():
        selected[name] = _resolve_depot_setting(value)
    selected["KAMERTON_REACTANT_DEVICE_OPTIMIZER_BACKEND"] = route
    if route == "cpu":
        selected.update(gpu_authority.HIDDEN_DEVICES)
    return (host.as_posix(), *parsed.command[1:]), selected


def _ensure_julia_precompiled(
    state: _RunState,
    host: Path,
    environment: Mapping[str, str],
    route: str,
    *,
    log_stem: Path | None = None,
) -> int:
    """Precompile the route's compile depot once before cold Julia coverage commands run."""
    if route in state.julia_precompiled_routes:
        return 0
    precompile_argv, precompile_env = _julia_precompile_launch(
        state.root, state.paths.quality_registry_path, host, route, environment
    )
    precompile_log = (
        None if log_stem is None else log_stem.with_name(f"{log_stem.name}.precompile-{route}")
    )
    exit_code = run_forwarded(
        precompile_argv,
        cwd=state.root,
        env=precompile_env,
        log_stem=precompile_log,
    )
    if exit_code == 0:
        state.julia_precompiled_routes.add(route)
        if route == "rocm":
            state.julia_precompiled_routes.add("cpu")
    return exit_code


def _launch_julia_command(
    state: _RunState,
    argv: tuple[str, ...],
    error: type[Exception],
    *,
    log_stem: Path | None = None,
) -> tuple[tuple[str, ...], int]:
    if state.julia_host is None or state.julia_environment is None or argv[0] != "julia":
        raise error("the activated Julia coverage host is absent")
    route = _REACTANT_COVERAGE_ROUTES.get(argv[-1], "cpu")
    precompile_exit = _ensure_julia_precompiled(
        state, state.julia_host, state.julia_environment, route, log_stem=log_stem
    )
    if precompile_exit != 0:
        return argv, precompile_exit
    exit_code = run_forwarded(
        (state.julia_host.as_posix(), *argv[1:]),
        cwd=state.root,
        env=_julia_route_environment(state.root, argv, state.julia_environment),
        log_stem=log_stem,
    )
    return argv, exit_code
