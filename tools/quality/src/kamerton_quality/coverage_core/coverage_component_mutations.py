"""Isolated valid/masked component-floor controls; never live measured minima."""

from collections.abc import Mapping
from pathlib import Path

from ..gate_registry import load_json_object
from . import coverage_components, coverage_source
from .coverage_gate import CoverageCounts, write_canonical_json


def execute_masked(root: Path, directory: Path) -> str:
    """A well-tested unrelated tool cannot conceal one wholly untested shared component."""
    decision = load_json_object(root / "spec/decisions/COV-001.json")
    # This authored counterexample is not a measured minimum for the real tools.
    fixture = directory / "component-floor-control"
    write_canonical_json(
        fixture / "spec/quality-gates.json",
        {"shared_component_minimums": {"quality_tools": 8000}},
    )
    files: list[Mapping[str, object]] = [
        {"path": path, "owner": "shared", "counts": coverage_source.counts_document(counts)}
        for path, counts in {
            "tools/quality/src/kamerton_quality/check.py": CoverageCounts(0, 1, 0, 0),
            "tools/test-harness/src/kamerton_benchmark/check.py": CoverageCounts(
                100000, 100000, 0, 0
            ),
        }.items()
    ]
    result: dict[str, object] = {"files": files, "engines": [], "status": "passed"}
    control: dict[str, object] = {
        "files": [
            {**row, "counts": coverage_source.counts_document(CoverageCounts(1, 1, 0, 0))}
            for row in files
        ],
        "engines": [],
        "status": "passed",
    }
    coverage_components.verify_component_floors(fixture, decision, control)
    if control["status"] != "passed":
        return "INVALID_CONTROL"
    coverage_components.verify_component_floors(fixture, decision, result)
    return "COV001_COMPONENT_MASKED" if result["status"] == "failed" else "NOT_REJECTED"
