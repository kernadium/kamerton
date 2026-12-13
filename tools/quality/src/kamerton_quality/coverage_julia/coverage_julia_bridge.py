"""Reactant-owned bridge follower of the existing strict LLVM collector.

This is not a C++ family census or a new collector. Projection requires the
unit expressions of the active COV-001 row; no unit is selected by default.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..coverage_core.coverage_source import (
    CensusFile,
    CoverageContribution,
    CoverageCounts,
    counts_document,
)
from ..coverage_cpp import coverage_cpp, coverage_cpp_environment
from ..coverage_evidence import coverage_raw_bindings
from ..source_ownership.source_ownership import SourceOwnershipEntry, owner_for_path
from ..source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES

BRIDGE_ROOT = "src/julia/Kamerton/deps/reactant_hip_target"
BRIDGE_SOURCE = f"{BRIDGE_ROOT}/target.cpp"
_BRIDGE_OWNER = "engine:julia"
BRIDGE_RAW_PATH = coverage_raw_bindings.JULIA_BRIDGE_RAW_PATH
BRIDGE_RETAINED_NAME = coverage_raw_bindings.JULIA_BRIDGE_RETAINED_NAME
BRIDGE_ENVIRONMENT_ID = "julia_reactant_bridge_child"
BRIDGE_COMMAND_IDS = (
    "julia_reactant_bridge_coverage_configure",
    "julia_reactant_bridge_coverage_build",
    "julia_reactant_bridge_profile_list",
    "julia_reactant_bridge_coverage_merge",
    coverage_raw_bindings.JULIA_BRIDGE_COLLECTION_COMMAND_ID,
)
_UNIT_EXPRESSIONS = {
    ("summary.lines.count", "summary.lines.covered"): "executable_lines",
    (
        "summary.lines.count + summary.branches.count",
        "summary.lines.covered + summary.branches.covered",
    ): "executable_lines_and_branches",
}


def _identity(root: Path, relative: str) -> Mapping[str, object]:
    path = root / relative
    if path.is_symlink() or not path.is_file():
        raise coverage_raw_bindings.CoverageArtifactError(f"bridge input not regular: {relative}")
    content = path.read_bytes()
    return {
        "path": relative,
        "byte_count": len(content),
        "sha256": coverage_raw_bindings.sha256_bytes(content),
    }


def build_census(
    root: Path, ownership: Sequence[SourceOwnershipEntry]
) -> coverage_cpp.CppCoverageCensus:
    directory = root / BRIDGE_ROOT
    if directory.is_symlink() or not directory.is_dir():
        raise coverage_raw_bindings.CoverageArtifactError("bridge source root is not regular")
    actual = []
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise coverage_raw_bindings.CoverageArtifactError("bridge tree contains a symlink")
        if path.suffix in CPP_SOURCE_SUFFIXES:
            actual.append(path.relative_to(root).as_posix())
    if actual != [BRIDGE_SOURCE] or owner_for_path(BRIDGE_SOURCE, ownership) != _BRIDGE_OWNER:
        raise coverage_raw_bindings.CoverageArtifactError("bridge source/once-owned census differs")
    row = _identity(root, BRIDGE_SOURCE)
    source = CensusFile(
        BRIDGE_SOURCE,
        cast(int, row["byte_count"]),
        cast(str, row["sha256"]),
        _BRIDGE_OWNER,
    )
    return coverage_cpp.CppCoverageCensus((source,), (), (source,), ())


def input_fields(root: Path, census: coverage_cpp.CppCoverageCensus) -> Mapping[str, object]:
    paths = sorted(
        path.relative_to(root).as_posix()
        for path in (root / BRIDGE_ROOT).rglob("*")
        if path.name == "CMakeLists.txt" or path.suffix in {".cmake", ".in"}
    )
    if f"{BRIDGE_ROOT}/CMakeLists.txt" not in paths:
        raise coverage_raw_bindings.CoverageArtifactError("bridge CMake input absent")
    return {
        "julia_bridge_source_census": [
            {**_identity(root, source.path), "owner": source.owner} for source in census.production
        ],
        "julia_bridge_build_inputs": [_identity(root, path) for path in paths],
        "julia_bridge_llvm_adapter_version": coverage_cpp.CPP_COVERAGE_ADAPTER_VERSION,
    }


def declared_unit(policy: Mapping[str, object] | None) -> str:
    units = policy.get("per_file_units") if policy is not None else None
    if not isinstance(units, dict):
        raise coverage_raw_bindings.CoverageArtifactError("bridge unit is not declared")
    total, covered = units.get("total_units"), units.get("covered_units")
    if not isinstance(total, str) or not isinstance(covered, str):
        raise coverage_raw_bindings.CoverageArtifactError("bridge unit expressions are unsupported")
    unit = _UNIT_EXPRESSIONS.get((total, covered))
    if unit is None:
        raise coverage_raw_bindings.CoverageArtifactError("bridge unit expressions are unsupported")
    if (
        policy is None
        or policy.get("owner") != _BRIDGE_OWNER
        or policy.get("production_files") != [BRIDGE_SOURCE]
    ):
        raise coverage_raw_bindings.CoverageArtifactError(
            "bridge declared ownership/source differs"
        )
    return unit


def require_raw_absent(root: Path) -> None:
    path = root / BRIDGE_RAW_PATH
    if path.exists() or path.is_symlink():
        raise coverage_raw_bindings.CoverageArtifactError(
            "bridge raw already exists before collection"
        )


def clear_stale_profiles(root: Path) -> None:
    """Same fresh-round profile rule as C++; confined to this bridge's directory."""
    directory = root / "build/coverage/julia-reactant-bridge/profiles"
    if directory.is_symlink() or (directory.exists() and not directory.is_dir()):
        raise coverage_raw_bindings.CoverageArtifactError("bridge profile directory is unsafe")
    directory.mkdir(parents=True, exist_ok=True)
    for path in directory.iterdir():
        if path.is_symlink() or not path.is_file() or path.suffix != ".profraw":
            raise coverage_raw_bindings.CoverageArtifactError("bridge profile entry is unsafe")
        path.unlink()


def projected_report(
    report: coverage_cpp.CppCoverageReport, unit: str
) -> coverage_cpp.CppCoverageReport:
    if unit == "executable_lines_and_branches":
        return report
    if unit != "executable_lines":
        raise coverage_raw_bindings.CoverageArtifactError("bridge unit is not declared")
    files = tuple(
        replace(
            item,
            counts=CoverageCounts(
                item.counts.covered_statements, item.counts.total_statements, 0, 0
            ),
        )
        for item in report.files
    )
    counts = CoverageCounts(report.counts.covered_statements, report.counts.total_statements, 0, 0)
    return replace(report, files=files, counts=counts)


def contribution(
    report: coverage_cpp.CppCoverageReport, unit: str, engines: Sequence[str]
) -> CoverageContribution:
    projected = coverage_cpp.project_cpp_coverage(
        projected_report(report, unit), engines, include_in_aggregate=True
    )
    return replace(
        projected,
        language_id="julia",
        language_total={"counts": counts_document(projected.counts), "language_id": "julia"},
    )


def raw_identity(
    raw: bytes, report: coverage_cpp.CppCoverageReport, unit: str, versions: Mapping[str, str]
) -> Mapping[str, object]:
    return {
        "adapter_version": report.adapter_version,
        "format_version": report.format_version,
        "path": BRIDGE_RAW_PATH,
        "raw_sha256": coverage_raw_bindings.sha256_bytes(raw),
        "retained_name": BRIDGE_RETAINED_NAME,
        "semantic_sha256": coverage_raw_bindings.sha256_bytes(
            rfc8785.dumps(
                cast(
                    Any,
                    {
                        "unit": unit,
                        "llvm": coverage_cpp.semantic_llvm_report(report).decode("utf-8"),
                    },
                )
            )
        ),
        "tool_versions": dict(sorted(versions.items())),
        "unit": unit,
    }


def observed_tools(root: Path, pins: Mapping[str, object] | None) -> Mapping[str, str]:
    if pins is None:
        raise coverage_raw_bindings.CoverageArtifactError("bridge LLVM toolchain pins absent")
    return coverage_cpp_environment.require_toolchain(
        coverage_cpp_environment.attested_host(root), pins
    )
