"""Evaluate one native-language contribution beside an empty Python fixture report.

The C++ and Rust mutation controls use this to reach the shared aggregate checks
with nothing but the contribution under test.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .coverage_gate import PythonRawReports, evaluate_raw_report
from .coverage_source import CensusFile, CoverageContribution

_PYTHON_FIXTURE_PATH = "python_fixture.py"


def _zero_python_report(path: str) -> Mapping[str, object]:
    return {
        "files": {
            path: {
                "excluded_lines": [],
                "summary": {
                    "covered_branches": 0,
                    "covered_lines": 0,
                    "excluded_lines": 0,
                    "num_branches": 0,
                    "num_statements": 0,
                },
            }
        },
        "meta": {"branch_coverage": True, "version": "7.18.0"},
    }


def evaluate_contribution_fixture(
    directory: Path,
    project_contribution: Callable[[], CoverageContribution],
    engine_ids: Sequence[str],
) -> Mapping[str, object]:
    """Write the one-line Python fixture, then project and evaluate the contribution."""

    (directory / _PYTHON_FIXTURE_PATH).write_text("\n", encoding="utf-8")
    python_source = CensusFile(_PYTHON_FIXTURE_PATH, 1, "0" * 64, "shared")
    contribution = project_contribution()
    python_report = _zero_python_report(_PYTHON_FIXTURE_PATH)
    return evaluate_raw_report(
        directory,
        PythonRawReports(python_report, python_report),
        (python_source,),
        engine_ids,
        (contribution,),
    )


__all__ = ["evaluate_contribution_fixture"]
