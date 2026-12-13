"""Read the shared benchmark component subfloor from COV-001 policy."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import cast

from .coverage_source import CoverageCounts, CoverageSourceError

COMPONENT_ID = "benchmark_harness"
SOURCE_ROOT = "tools/test-harness/src/kamerton_benchmark"
BELOW_RULE = "COV001_BENCHMARK_HARNESS_BELOW"
_FULL_SCALE_BASIS_POINTS = 10000


@dataclass(frozen=True, slots=True)
class BenchmarkFloor:
    source_root: str
    minimum_basis_points: int
    judged_report: str


def _declared_row(decision: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if decision is None:
        return None
    thresholds = decision.get("thresholds")
    if thresholds is None:
        return None
    if not isinstance(thresholds, dict):
        raise CoverageSourceError("coverage thresholds must be an object")
    rows = thresholds.get("protected_source_subfloors", [])
    if not isinstance(rows, list):
        raise CoverageSourceError("protected subfloors must be an array")
    if any(not isinstance(row, dict) for row in rows):
        raise CoverageSourceError("protected subfloor must be an object")
    matches = [row for row in rows if row.get("component_id") == COMPONENT_ID]
    if not matches:
        return None
    if len(matches) != 1:
        raise CoverageSourceError("benchmark subfloor must occur exactly once")
    return cast(Mapping[str, object], matches[0])


def read_floor(decision: Mapping[str, object] | None) -> BenchmarkFloor | None:
    """Read only the approved component kind; its selected minimum is never a code constant."""

    row = _declared_row(decision)
    if row is None:
        return None
    minimum = _minimum(row)
    if (
        row.get("source_root") != SOURCE_ROOT
        or row.get("requires_total_units_greater_than_zero") is not True
    ):
        raise CoverageSourceError("benchmark source or nonempty requirement differs")
    scope = row.get("execution_scope")
    report = scope.get("judged_report") if isinstance(scope, dict) else None
    if (
        not isinstance(report, dict)
        or report.get("command_id") != "python_coverage_json"
        or report.get("retained_name") != "python-coverage.json"
    ):
        raise CoverageSourceError("benchmark floor requires the merged Python report")
    return BenchmarkFloor(SOURCE_ROOT, minimum, cast(str, report["retained_name"]))


def _minimum(row: Mapping[str, object]) -> int:
    minimum = row.get("minimum_basis_points")
    if (
        isinstance(minimum, bool)
        or not isinstance(minimum, int)
        or not 1 <= minimum <= _FULL_SCALE_BASIS_POINTS
    ):
        raise CoverageSourceError("benchmark minimum must be integer basis points")
    expected = (
        f"10000 * benchmark_harness_covered_units >= {minimum} * benchmark_harness_total_units"
    )
    if row.get("pass_rule") != expected:
        raise CoverageSourceError("benchmark arithmetic rule differs from its declared minimum")
    return minimum


def component_counts(
    floor: BenchmarkFloor | None, files: Sequence[Mapping[str, object]]
) -> CoverageCounts:
    """Restrict the already validated merged file results to the declared shared component."""

    totals = CoverageCounts(0, 0, 0, 0)
    if floor is None:
        return totals
    for file in files:
        path = file["path"]
        if isinstance(path, str) and path.startswith(floor.source_root + "/"):
            if file["owner"] != "shared":
                raise CoverageSourceError("benchmark source ownership must remain shared")
            counts = cast(Mapping[str, int], file["counts"])
            totals += CoverageCounts(
                counts["covered_statements"],
                counts["total_statements"],
                counts["covered_branches"],
                counts["total_branches"],
            )
    return totals
