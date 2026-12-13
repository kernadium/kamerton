"""Input dependencies of the existing authenticated coverage command sequence."""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, cast

from ..coverage_core.coverage_gate import load_coverage_decision
from ..coverage_cpp import coverage_cpp_input as cpp
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError
from ..coverage_evidence.coverage_scope import FULL_COVERAGE_SCOPE, CoverageScope
from ..coverage_julia import coverage_julia_bridge as bridge
from ..coverage_julia import coverage_julia_input as julia
from ..coverage_rust import coverage_rust_input as rust
from ..coverage_rust import coverage_rust_partial
from ..gate_registry import load_engine_ids
from . import coverage_execution_commands as execution

if TYPE_CHECKING:
    from ..coverage_evidence.coverage_raw_reuse import CoveragePart


@dataclass(frozen=True, slots=True)
class PartSelection:
    """A selected unit census with durable reasons for every refusal to carry."""

    run: frozenset[str]
    kept: tuple[CoveragePart, ...]
    refusals: Mapping[str, str]


def select_reusable_parts(
    parts: Sequence[CoveragePart], inputs: Mapping[str, Mapping[str, str]], *, root: Path
) -> PartSelection:
    reuse = importlib.import_module("kamerton_quality.coverage_evidence.coverage_raw_reuse")

    indexed = {part.part_id: part for part in parts}
    if len(indexed) != len(parts) or set(indexed) - inputs.keys():
        raise CoverageArtifactError("coverage part census is invalid")
    kept: list[CoveragePart] = []
    refusals: dict[str, str] = {}
    for identifier, expected in inputs.items():
        part = indexed.get(identifier)
        if part is None:
            refusals[identifier] = "coverage part is missing"
            continue
        try:
            reuse.validate_part(part, expected, root=root)
        except (ValueError, OSError) as error:
            refusals[identifier] = f"{type(error).__name__}: {error}"
        else:
            kept.append(part)
    return PartSelection(frozenset(refusals), tuple(kept), refusals)


def collector_policy_bytes(content: bytes, _owners: frozenset[str]) -> bytes:
    """Preserve complete policy bytes consumed by current engine-bound producer identities."""
    return content


def registered_commands(root: Path) -> tuple[Mapping[str, object], ...]:
    """Read the existing complete command census without preparing or launching a child."""
    paths = execution.default_coverage_paths(root)
    policy = load_coverage_decision(paths)
    engines = load_engine_ids(paths.engine_registry_path)
    components = rust.load_component_ids(root, paths.quality_registry_path)
    return execution._active_commands(
        cast(Mapping[str, object], policy["execution"]),
        engines,
        rust.is_active(components),
        cpp.is_active(components),
        diagnostics_active="hardware_limits_native" in components,
    )


def registered_part_commands(
    root: Path, part_id: str, *, scope: CoverageScope = FULL_COVERAGE_SCOPE
) -> tuple[Mapping[str, object], ...]:
    """Read one complete registered collector unit."""
    commands = registered_commands(root)
    tooling = {
        "python_coverage_erase",
        "python_harness_coverage_run",
        "python_quality_coverage_run",
        "python_coverage_combine",
        "python_coverage_json",
    }
    groups = {
        "rust": {"rust_llvm_cov_json"},
        "cpp": {*cpp.CPP_FAMILY_COMMAND_IDS, *cpp.CPP_DIAGNOSTIC_COMMAND_IDS},
        "julia": set(julia.JULIA_COMMAND_IDS),
        "integrity": {"integrity_check_tests", "integrity_mutate_checkers", "coverage_census"},
        "python": {str(row["id"]) for row in commands if str(row["id"]).startswith("python_")}
        - {"python_harness_coverage_run", "python_quality_coverage_run"},
        "tooling": tooling,
        "dotnet": {str(row["id"]) for row in commands if str(row["id"]).startswith("dotnet_")},
    }
    if part_id not in groups:
        raise ValueError("coverage part is not registered")
    selected = tuple(row for row in commands if row["id"] in groups[part_id])
    if not selected:
        raise ValueError("coverage part has no registered commands")
    selected_rust = scope.rust_engines_for(part_id)
    if selected_rust is not None:
        return tuple(
            coverage_rust_partial.scoped_command(row, root, selected_rust) for row in selected
        )
    return selected


def require_part_commands(
    root: Path,
    part_id: str,
    observations: Sequence[Mapping[str, object]],
    *,
    scope: CoverageScope = FULL_COVERAGE_SCOPE,
) -> tuple[str, ...]:
    """Require every command in a collector unit, never a convenient successful subset."""
    expected = {str(row["id"]): row for row in registered_part_commands(root, part_id, scope=scope)}
    actual = {str(row.get("id")): row for row in observations}
    if len(actual) != len(observations) or actual.keys() != expected.keys():
        raise ValueError("coverage part command denominator differs")
    if any(actual[key].get("argv") != row["argv"] for key, row in expected.items()):
        raise ValueError("coverage part command arguments differ")
    core = importlib.import_module("kamerton_quality.coverage_execution.coverage_python_core")
    policy = importlib.import_module(
        "kamerton_quality.coverage_execution.coverage_python_core_policy"
    )
    if policy.enabled(root):
        for key, row in expected.items():
            argv = row.get("argv")
            coverage_run = isinstance(argv, list) and argv[1:4] == ["-m", "coverage", "run"]
            if key in core.SUITES and not coverage_run:
                raise CoverageArtifactError("Python coverage invocation differs")
            if coverage_run:
                if key not in core.SUITES:
                    raise CoverageArtifactError("Python suite source-floor binding is absent")
                core.validate_record(actual[key].get("python_coverage_core"), key, root=root)
    return tuple(sorted(expected))


def preflight_command_ids(commands: Sequence[Mapping[str, object]]) -> frozenset[str]:
    """Existing admission producers, not an alternate command registry."""
    return frozenset(str(row["id"]) for row in commands) & {
        "integrity_check_tests",
        "integrity_mutate_checkers",
        "coverage_census",
        "dotnet_restore_locked",
        "dotnet_build_release",
    }


_PYTHON_COVERAGE_RUNS = (
    "python_coverage_run",
    "python_triton_coverage_run",
    "python_jax_coverage_run",
    "python_iree_coverage_run",
    "python_harness_coverage_run",
    "python_quality_coverage_run",
)


def _python_dependencies(identifiers: frozenset[str]) -> dict[str, tuple[str, ...]]:
    canonical_combine = "python_canonical_suite_coverage_combine"
    merged_combine = "python_coverage_combine"
    return {
        **dict.fromkeys(_PYTHON_COVERAGE_RUNS, ("python_coverage_erase",)),
        canonical_combine: ("python_coverage_run",),
        "python_canonical_suite_coverage_json": (
            (canonical_combine,) if canonical_combine in identifiers else ("python_coverage_run",)
        ),
        merged_combine: (*_PYTHON_COVERAGE_RUNS, "python_canonical_suite_coverage_json"),
        "python_coverage_json": (
            (merged_combine,) if merged_combine in identifiers else _PYTHON_COVERAGE_RUNS
        ),
    }


def command_dependencies(
    commands: Sequence[Mapping[str, object]], *, dotnet_active: bool
) -> Mapping[str, frozenset[str]]:
    """Link existing artifact producers; never register or reorder commands here."""
    identifiers = frozenset(cast(str, command["id"]) for command in commands)
    preflight = ("integrity_check_tests", "integrity_mutate_checkers", "coverage_census")
    inputs = {
        "dotnet_build_release": ("dotnet_restore_locked",),
        **dict.fromkeys(preflight, ("dotnet_build_release",) if dotnet_active else ()),
        **_python_dependencies(identifiers),
        cpp.CPP_EXPORT_COMMAND_IDS[0]: (
            cpp.CPP_HIP_COMMAND_IDS[-1],
            cpp.CPP_KOKKOS_COMMAND_IDS[-1],
            cpp.CPP_DIAGNOSTIC_COMMAND_IDS[-1],
        ),
        cpp.CPP_DIAGNOSTIC_COMMAND_IDS[0]: (
            cpp.CPP_HIP_COMMAND_IDS[-1],
            cpp.CPP_KOKKOS_COMMAND_IDS[-1],
        ),
        cpp.CPP_EXPORT_COMMAND_IDS[1]: (cpp.CPP_EXPORT_COMMAND_IDS[0],),
        **dict.fromkeys(julia.JULIA_LINE_COMMAND_IDS, ("julia_coverage_clean",)),
        julia.JULIA_ROCM_LINE_COMMAND: (
            "julia_coverage_clean",
            bridge.BRIDGE_COMMAND_IDS[1],
        ),
        "julia_native_lcov": julia.JULIA_LINE_COMMAND_IDS,
        bridge.BRIDGE_COMMAND_IDS[2]: (
            bridge.BRIDGE_COMMAND_IDS[1],
            julia.JULIA_ROCM_LINE_COMMAND,
        ),
    }
    for chain in (
        cpp.CPP_HIP_COMMAND_IDS,
        cpp.CPP_KOKKOS_COMMAND_IDS,
        cpp.CPP_DIAGNOSTIC_COMMAND_IDS,
        bridge.BRIDGE_COMMAND_IDS[:2],
        bridge.BRIDGE_COMMAND_IDS[2:],
    ):
        inputs.update({current: (prior,) for prior, current in pairwise(chain)})
    previous_dotnet_test: str | None = None
    for command in commands:
        identifier = cast(str, command["id"])
        if identifier.startswith("dotnet_coverlet_"):
            argv = cast(Sequence[str], command["argv"])
            merged = (
                previous_dotnet_test
                if any(arg.startswith("/p:MergeWith=") for arg in argv)
                else None
            )
            inputs[identifier] = ("dotnet_build_release", *((merged,) if merged else ()))
            previous_dotnet_test = identifier
    independent_preflight = {*preflight, "dotnet_restore_locked", "dotnet_build_release"}
    return {
        identifier: (
            identifiers - {identifier}
            if identifier == "coverage_verify"
            else frozenset(inputs.get(identifier, ()))
            | (frozenset(preflight) if identifier not in independent_preflight else frozenset())
        )
        & identifiers
        for identifier in identifiers
    }
