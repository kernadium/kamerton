"""Compose genuine Python observations by source/line/branch identity, never by count addition."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import cast

from coverage.parser import PythonParser

from ..coverage_core import coverage_source
from ..coverage_core.coverage_gate import CoverageError
from ..coverage_core.coverage_gate import _coverage_counts as checked_counts
from ..coverage_core.coverage_gate import _mapping as object_value
from ..coverage_core.coverage_gate import _normalized_python_files as normalized_files
from ..coverage_core.coverage_source import CensusFile

_LINE_FIELDS = ("executed_lines", "missing_lines")
_BRANCH_FIELDS = ("executed_branches", "missing_branches")
_ARC_WIDTH = 2


def _lines(value: object) -> frozenset[int]:
    if not isinstance(value, list) or any(type(line) is not int or line <= 0 for line in value):
        raise CoverageError("COV001_INVALID_INPUT", "Python observed line identity is invalid")
    if len(value) != len(set(value)):
        raise CoverageError("COV001_INVALID_INPUT", "Python observed lines are duplicated")
    return frozenset(cast(list[int], value))


def _branches(value: object) -> frozenset[tuple[int, int]]:
    if not isinstance(value, list):
        raise CoverageError("COV001_BRANCH_DATA_MISSING", "Python observed branches are absent")
    result: set[tuple[int, int]] = set()
    for branch in value:
        if (
            not isinstance(branch, list)
            or len(branch) != _ARC_WIDTH
            or any(type(line) is not int or line == 0 for line in branch)
            or branch[0] <= 0
        ):
            raise CoverageError(
                "COV001_INVALID_INPUT", "Python observed branch identity is invalid"
            )
        pair = (branch[0], branch[1])
        if pair in result:
            raise CoverageError("COV001_INVALID_INPUT", "Python observed branches are duplicated")
        result.add(pair)
    return frozenset(result)


def _source_units(path: Path) -> tuple[frozenset[int], frozenset[tuple[int, int]], tuple[int, ...]]:
    analysis = coverage_source.analyze_coverage_source(path)
    if analysis.has_coverage_pragma:
        raise CoverageError("COV001_SOURCE_PRAGMA", "Python source contains a coverage pragma")
    parser = PythonParser(
        filename=str(path), exclude=coverage_source._TYPE_SCAFFOLDING_EXCLUSION_REGEX
    )
    parser.parse_source()
    exits = parser.exit_counts()
    arcs = frozenset(arc for arc in parser.arcs() if exits.get(arc[0], 0) > 1)
    return frozenset(parser.statements), arcs, analysis.excluded_lines


def _observations(
    row: Mapping[str, object],
    statements: frozenset[int],
    branches: frozenset[tuple[int, int]],
    exclusions: tuple[int, ...],
) -> tuple[frozenset[int], frozenset[tuple[int, int]]]:
    executed, missing = (_lines(row.get(name)) for name in _LINE_FIELDS)
    executed_arcs, missing_arcs = (_branches(row.get(name)) for name in _BRANCH_FIELDS)
    counts = checked_counts(row, exclusions)
    if (
        executed & missing
        or executed | missing != statements
        or executed_arcs & missing_arcs
        or executed_arcs | missing_arcs != branches
        or (
            counts.covered_statements,
            counts.total_statements,
            counts.covered_branches,
            counts.total_branches,
        )
        != (len(executed), len(statements), len(executed_arcs), len(branches))
    ):
        raise CoverageError(
            "COV001_INVALID_INPUT", "Python observation denominator or counts differ"
        )
    return executed, executed_arcs


def _merged_file(path: Path, rows: Sequence[Mapping[str, object]]) -> Mapping[str, object]:
    statements, branches, exclusions = _source_units(path)
    lines: set[int] = set()
    arcs: set[tuple[int, int]] = set()
    for row in rows:
        covered, taken = _observations(row, statements, branches, exclusions)
        lines.update(covered)
        arcs.update(taken)
    missing_arcs = branches - arcs
    partial = {start for start, _end in missing_arcs} & {start for start, _end in arcs}
    return {
        "executed_lines": sorted(lines),
        "missing_lines": sorted(statements - lines),
        "excluded_lines": list(exclusions),
        "executed_branches": [list(arc) for arc in sorted(arcs)],
        "missing_branches": [list(arc) for arc in sorted(missing_arcs)],
        "summary": {
            "covered_lines": len(lines),
            "num_statements": len(statements),
            "excluded_lines": len(exclusions),
            "num_branches": len(branches),
            "covered_branches": len(arcs),
            "missing_branches": len(missing_arcs),
            "num_partial_branches": len(partial),
            "missing_lines": len(statements - lines),
        },
    }


def merge_observations(
    root: Path,
    reports: Sequence[tuple[Mapping[str, object], Mapping[str, str]]],
    sources: Sequence[CensusFile],
    engine_ids: Sequence[str],
) -> Mapping[str, object]:
    """Union only matching source observations; every current source still needs a valid row.

    Hash maps are authenticated against each producer's original Git source by part replay.
    A changed foreign file cannot donate old hits. It is supplied by its current owning part,
    or the unchanged complete source denominator refuses the composition.
    """
    if not reports or not sources or len({row.path for row in sources}) != len(sources):
        raise CoverageError("COV001_MISSING_SOURCE_REPORT", "Python part source census is empty")
    expected = {source.path: source for source in sources}
    normalized: list[tuple[Mapping[str, object], Mapping[str, str]]] = []
    for raw, hashes in reports:
        # Reuse the existing canonical path, version and branch-mode validation. A historical
        # part may predate a new foreign source, but it cannot add an unclassified source.
        subset = tuple(source for source in sources if source.path in hashes)
        current_raw = {
            **raw,
            "files": {
                path: row
                for path, row in object_value(raw.get("files"), "Python files").items()
                if path in expected
            },
        }
        files = normalized_files(current_raw, subset, engine_ids)
        normalized.append((files, hashes))
    result: dict[str, object] = {}
    for relative, source in expected.items():
        if hashlib.sha256((root / relative).read_bytes()).hexdigest() != source.sha256:
            raise CoverageError("COV001_INVALID_INPUT", "current Python source identity changed")
        rows = [
            object_value(files[relative], relative)
            for files, hashes in normalized
            if relative in files and hashes.get(relative) == source.sha256
        ]
        if not rows:
            raise CoverageError(
                "COV001_MISSING_SOURCE_REPORT", f"no current observation: {relative}"
            )
        result[relative] = _merged_file(root / relative, rows)
    return {"meta": {"version": "7.18.0", "branch_coverage": True}, "files": result}
