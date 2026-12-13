"""Fixture steps the C++ and Rust COV-001 negative controls share.

The two adapters differ in the paths, error classes, report types and validators they pass in;
each function here takes those as arguments and holds only the step that is the same for both.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from . import coverage_artifacts
from .coverage_gate import CoverageCounts, write_canonical_json

GENERIC_MUTATION_IDS = frozenset(
    {
        "COV001_DUPLICATE_OWNER",
        "COV001_EMPTY_DENOMINATOR",
        "COV001_ENGINE_MASKED",
        "COV001_ROUNDING",
        "COV001_TAMPERED_RAW",
    }
)


def write_duplicate_owner_ownership(path: Path, roots: Sequence[str]) -> None:
    """Write an ownership file in which the first root is listed twice."""

    entries = [{"owner": "shared", "path": root} for root in roots]
    entries.insert(1, entries[0])
    write_canonical_json(
        path, {"entries": entries, "ownership_model": "longest_prefix", "revision": 1}
    )


def llvm_summary(counts: CoverageCounts, *, compute_percent: bool = False) -> Mapping[str, object]:
    """Render one LLVM coverage JSON summary block matching the pinned export field set."""

    line_percent: int | float = (
        100 * counts.covered_statements / counts.total_statements if compute_percent else 0
    )
    branch_percent: int | float = (
        100 * counts.covered_branches / counts.total_branches if compute_percent else 0
    )
    return {
        "branches": {
            "count": counts.total_branches,
            "covered": counts.covered_branches,
            "notcovered": counts.total_branches - counts.covered_branches,
            "percent": branch_percent,
        },
        "functions": {"count": 0, "covered": 0, "percent": 0},
        "instantiations": {"count": 0, "covered": 0, "percent": 0},
        "lines": {
            "count": counts.total_statements,
            "covered": counts.covered_statements,
            "percent": line_percent,
        },
        "mcdc": {"count": 0, "covered": 0, "notcovered": 0, "percent": 0},
        "regions": {"count": 0, "covered": 0, "notcovered": 0, "percent": 0},
    }


def tampered_raw_outcome(
    directory: Path,
    retained_name: str,
    expected: bytes,
    validate: Callable[[Path, bytes], object],
) -> str:
    """Retain a report, change its bytes, and require the replay validator to refuse it."""

    evidence = directory / "retained"
    coverage_artifacts.retain_new(
        evidence,
        {
            "coverage-report.json": b"{}",
            coverage_artifacts.PYTHON_RETAINED_NAME: b"{}",
            retained_name: expected,
        },
    )
    (evidence / retained_name).write_bytes(b"tampered")
    try:
        validate(evidence, expected)
    except coverage_artifacts.CoverageArtifactError:
        return "COV001_TAMPERED_RAW"
    return "NOT_REJECTED"
