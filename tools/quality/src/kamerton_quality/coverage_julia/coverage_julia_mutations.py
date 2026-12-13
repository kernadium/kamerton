"""Julia fixtures for the existing COV001 control and selected native rule IDs."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import rfc8785

from ..gate_registry import RegistryError, load_engine_ids
from ..source_ownership.source_ownership import SourceOwnershipEntry
from . import coverage_julia as julia

MUTATION_IDS = frozenset(
    {
        "COV001_JULIA_LINE_DATA_MISSING",
        "COV001_JULIA_BRANCH_DATA_PRESENT",
        "COV001_JULIA_NONDETERMINISTIC_PATH",
        "COV001_JULIA_MISSING_SOURCE_REPORT",
        "COV001_JULIA_UNBOUND_EXCLUSION",
    }
)


def fixture(directory: Path) -> tuple[bytes, julia.JuliaCoverageCensus]:
    root = julia.JULIA_ROOT
    for relative in (*julia.JULIA_PRODUCTION_ROOTS, *julia.JULIA_TEST_ROOTS):
        (directory / relative).mkdir(parents=True, exist_ok=True)
    paths = (
        f"{root}/src/shared.jl",
        f"{root}/ext/reactant.jl",
        f"{root}/quality.jl",
        f"{root}/native_lcov.jl",
        f"{root}/source_audit.jl",
        f"{root}/reactant_deprecation_guard.jl",
    )
    for relative in paths:
        (directory / relative).write_bytes(b"value(x) = x + 1\n")
    manifest = directory / julia.JULIA_NONREPORTABLE_PATH
    manifest.parent.mkdir(parents=True)
    manifest.write_bytes(rfc8785.dumps({"revision": 1, "files": []}))
    ownership = (
        SourceOwnershipEntry(root, "shared"),
        SourceOwnershipEntry(f"{root}/ext", "engine:julia"),
    )
    census = julia.build_julia_census(directory, ownership)
    raw = "".join(
        f"SF:{path}\nDA:1,1\nLH:1\nLF:1\nend_of_record\n" for path in sorted(paths)
    ).encode()
    return raw, census


def execute(repository_root: Path, mutation_id: str, directory: Path) -> str:
    del repository_root
    raw, census = fixture(directory)
    engine = f"{julia.JULIA_ROOT}/ext/reactant.jl".encode()
    if mutation_id == "COV001_JULIA_LINE_DATA_MISSING":
        raw = raw.replace(b"DA:1,1\n", b"", 1)
    elif mutation_id == "COV001_JULIA_BRANCH_DATA_PRESENT":
        raw = raw.replace(b"LH:1\n", b"BRF:0\nLH:1\n", 1)
    elif mutation_id == "COV001_JULIA_NONDETERMINISTIC_PATH":
        raw = raw.replace(engine, b"../escaped.jl")
    elif mutation_id == "COV001_JULIA_MISSING_SOURCE_REPORT":
        raw = raw.replace(b"SF:" + engine + b"\nDA:1,1\nLH:1\nLF:1\nend_of_record\n", b"")
    elif mutation_id == "COV001_JULIA_UNBOUND_EXCLUSION":
        manifest = directory / julia.JULIA_NONREPORTABLE_PATH
        manifest.write_bytes(
            rfc8785.dumps(
                cast(
                    Any,
                    {
                        "revision": 1,
                        "files": [{"path": f"{julia.JULIA_ROOT}/src/missing.jl"}],
                    },
                )
            )
        )
        try:
            ownership = (SourceOwnershipEntry(julia.JULIA_ROOT, "shared"),)
            julia.build_julia_census(directory, ownership)
        except julia.JuliaCoverageError as error:
            return error.rule_id
        return "NOT_REJECTED"
    else:
        raise RegistryError("unknown Julia coverage mutation")
    try:
        julia.parse_lcov_report(raw, census, directory)
    except julia.JuliaCoverageError as error:
        return error.rule_id
    return "NOT_REJECTED"


def run_clean_control(repository_root: Path, directory: Path) -> None:
    if "julia" not in load_engine_ids(repository_root / "spec/engines.json"):
        return
    selected = directory / "julia-realization"
    selected.mkdir()
    raw, census = fixture(selected)
    report = julia.parse_lcov_report(raw, census, selected)
    expected = len(census.reportable)
    if report.counts.total_units != expected or report.counts.covered_units != expected:
        raise RegistryError("Julia coverage clean control failed")


def require_decision_denominator(decision: Mapping[str, object]) -> None:
    denominator = decision.get("denominator")
    if not isinstance(denominator, dict) or "julia" not in denominator:
        return
    controls = decision.get("negative_controls")
    required = controls.get("julia_required_ids") if isinstance(controls, dict) else None
    if (
        not isinstance(required, list)
        or frozenset(required) != MUTATION_IDS
        or len(required) != len(MUTATION_IDS)
    ):
        raise RegistryError("Julia coverage mutation denominator differs")
