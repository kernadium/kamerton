"""Julia native/CoverageTools executable-line adapter; no branch measurement.

The selected limitation is bound to the retained native LCOV and pinned writer,
not inferred branch hits. LLVM bridge evidence is a distinct collector input.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

import rfc8785

from ..coverage_core.coverage_source import (
    CensusFile,
    CoverageContribution,
    CoverageCounts,
    project_language_coverage,
)
from ..coverage_evidence import coverage_raw_bindings
from ..coverage_evidence.coverage_raw_bindings import sha256_bytes
from ..source_ownership.source_ownership import SourceOwnershipEntry, owner_for_path

JULIA_RAW_PATH = coverage_raw_bindings.JULIA_RAW_PATH
JULIA_RETAINED_NAME = coverage_raw_bindings.JULIA_RETAINED_NAME
JULIA_COLLECTION_COMMAND_ID = coverage_raw_bindings.JULIA_COLLECTION_COMMAND_ID
JULIA_CLI_INPUT = f"julia={JULIA_RAW_PATH}"
JULIA_ADAPTER_VERSION = 1
_MINIMUM_RECORD_LINES = 4
JULIA_NONREPORTABLE_PATH = "spec/coverage/julia-nonreportable-files.json"
JULIA_ROOT = "src/julia/Kamerton"
JULIA_PRODUCTION_ROOTS = tuple(f"{JULIA_ROOT}/{name}" for name in ("src", "ext", "bin"))
JULIA_TEST_ROOTS = (f"{JULIA_ROOT}/test",)
JULIA_PRODUCTION_ENTRIES = tuple(
    f"{JULIA_ROOT}/{name}"
    for name in ("native_lcov.jl", "quality.jl", "reactant_deprecation_guard.jl", "source_audit.jl")
)
# The pinned CoverageTools writer emits line records, not branches.
# The collector label names the runtime configuration, not a completed run.
JULIA_LINE_LIMITATION: Mapping[str, object] = {
    "branch_measurement": "cannot_reach",
    "collector": "Julia 1.13.4 native / CoverageTools 1.4.2",
    "lcov_writer_sha256": "b4c8bd9a5659b4a8c2ee9f2cc09e16313a131a820c94bae8164364f0e7da5d64",
    "retained_format_evidence_sha256": (
        "84cc73986b796eb5218f1140bfa5d02c217e7761be4ae4658576bafe64244112"
    ),
    "unit": "executable_lines",
}


class JuliaCoverageError(ValueError):
    rule_id = "COV001_JULIA_LINE_DATA_MISSING"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.rule_id}: {message}")


class JuliaBranchDataError(JuliaCoverageError):
    rule_id = "COV001_JULIA_BRANCH_DATA_PRESENT"


class JuliaPathError(JuliaCoverageError):
    rule_id = "COV001_JULIA_NONDETERMINISTIC_PATH"


class JuliaMissingSourceError(JuliaCoverageError):
    rule_id = "COV001_JULIA_MISSING_SOURCE_REPORT"


class JuliaExclusionError(JuliaCoverageError):
    rule_id = "COV001_JULIA_UNBOUND_EXCLUSION"


@dataclass(frozen=True, slots=True)
class JuliaCoverageCensus:
    production: tuple[CensusFile, ...]
    tests: tuple[CensusFile, ...]
    reportable: tuple[CensusFile, ...]
    nonreportable: tuple[CensusFile, ...]


@dataclass(frozen=True, slots=True)
class JuliaFileCoverage:
    source: CensusFile
    counts: CoverageCounts


@dataclass(frozen=True, slots=True)
class JuliaCoverageReport:
    files: tuple[JuliaFileCoverage, ...]
    counts: CoverageCounts
    exported: tuple[tuple[str, tuple[tuple[int, int], ...]], ...]
    adapter_version: int = JULIA_ADAPTER_VERSION


def _relative(raw: str, repository_root: Path) -> str:
    prefix = repository_root.resolve().as_posix() + "/"
    relative = raw.removeprefix(prefix) if raw.startswith(prefix) else raw
    path = PurePosixPath(relative)
    if (
        not relative
        or "\\" in relative
        or "\0" in relative
        or path.is_absolute()
        or path.as_posix() != relative
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise JuliaPathError(f"source path is not repository-relative: {raw!r}")
    return relative


def _source(root: Path, path: Path, owner: str) -> CensusFile:
    if path.is_symlink() or not path.is_file():
        raise JuliaPathError(f"source is not regular: {path}")
    content = path.read_bytes()
    return CensusFile(path.relative_to(root).as_posix(), len(content), sha256_bytes(content), owner)


def _nonreportable(path: Path, production: Mapping[str, CensusFile]) -> tuple[CensusFile, ...]:
    return coverage_raw_bindings.load_nonreportable_manifest(
        path, production, JuliaExclusionError, trailing_newline=False
    )


def build_julia_census(
    repository_root: Path, ownership: Sequence[SourceOwnershipEntry]
) -> JuliaCoverageCensus:
    """Count the shipping package's production roots and entry files; census tests separately."""

    production: list[CensusFile] = []
    tests: list[CensusFile] = []
    for directory in (*JULIA_PRODUCTION_ROOTS, *JULIA_TEST_ROOTS):
        declared = repository_root / directory
        if declared.is_symlink() or not declared.is_dir():
            raise JuliaMissingSourceError(f"missing Julia root: {directory}")
        for path in sorted(declared.rglob("*")):
            if path.is_symlink():
                raise JuliaPathError(f"Julia tree contains a symlink: {path}")
            if path.suffix != ".jl" or not path.is_file():
                continue
            relative = path.relative_to(repository_root).as_posix()
            test = directory.endswith("/test")
            owner = "test" if test else owner_for_path(relative, ownership)
            target = tests if test else production
            target.append(_source(repository_root, path, owner))
    production.extend(
        _source(repository_root, repository_root / relative, owner_for_path(relative, ownership))
        for relative in JULIA_PRODUCTION_ENTRIES
    )
    production.sort(key=lambda item: item.path)
    if not production:
        raise JuliaMissingSourceError("Julia production census is empty")
    excluded = _nonreportable(
        repository_root / JULIA_NONREPORTABLE_PATH, {row.path: row for row in production}
    )
    excluded_paths = {row.path for row in excluded}
    reportable = tuple(row for row in production if row.path not in excluded_paths)
    if not reportable:
        raise JuliaCoverageError("Julia executable-line denominator is empty")
    return JuliaCoverageCensus(tuple(production), tuple(tests), reportable, excluded)


def _unsigned(value: str, label: str) -> int:
    if not value.isascii() or not value.isdecimal() or (len(value) > 1 and value[0] == "0"):
        raise JuliaCoverageError(f"{label} is not a canonical nonnegative integer")
    return int(value)


def _record(lines: Sequence[str], root: Path) -> tuple[str, tuple[tuple[int, int], ...]]:
    if (
        len(lines) < _MINIMUM_RECORD_LINES
        or not lines[0].startswith("SF:")
        or lines[-1] != "end_of_record"
    ):
        raise JuliaCoverageError("LCOV record boundaries differ")
    path = _relative(lines[0][3:], root)
    rows: list[tuple[int, int]] = []
    for line in lines[1:-3]:
        if not line.startswith("DA:") or line[3:].count(",") != 1:
            raise JuliaCoverageError("LCOV native line record differs")
        coordinate, hits = line[3:].split(",")
        rows.append((_unsigned(coordinate, "line coordinate"), _unsigned(hits, "line hits")))
    coordinates = [coordinate for coordinate, _hits in rows]
    if coordinates != sorted(set(coordinates)) or 0 in coordinates:
        raise JuliaCoverageError("LCOV coordinates are not increasing and unique")
    if not lines[-3].startswith("LH:") or not lines[-2].startswith("LF:"):
        raise JuliaCoverageError("LCOV line summary is missing")
    covered = _unsigned(lines[-3][3:], "LH")
    total = _unsigned(lines[-2][3:], "LF")
    if total != len(rows) or covered != sum(hits > 0 for _line, hits in rows):
        raise JuliaCoverageError("LCOV summary disagrees with executable lines")
    return path, tuple(rows)


def _records(raw: bytes, root: Path) -> tuple[tuple[str, tuple[tuple[int, int], ...]], ...]:
    try:
        text = raw.decode("utf-8")
    except UnicodeError as error:
        raise JuliaCoverageError("LCOV is not UTF-8") from error
    lines = text.splitlines()
    if any(line.startswith(("BRDA:", "BRF:", "BRH:")) for line in lines):
        raise JuliaBranchDataError("Julia native collector cannot emit branch data")
    if not text.endswith("\n") or "\r" in text or not lines:
        raise JuliaCoverageError("LCOV writer framing differs")
    records: list[tuple[str, tuple[tuple[int, int], ...]]] = []
    start = 0
    for index, line in enumerate(lines):
        if line == "end_of_record":
            records.append(_record(lines[start : index + 1], root))
            start = index + 1
    if start != len(lines):
        raise JuliaCoverageError("LCOV record is truncated")
    paths = [path for path, _rows in records]
    if paths != sorted(set(paths)):
        raise JuliaPathError("LCOV sources are not sorted and unique")
    return tuple(records)


def _production_files(
    records: Sequence[tuple[str, tuple[tuple[int, int], ...]]],
    census: JuliaCoverageCensus,
    root: Path,
) -> tuple[JuliaFileCoverage, ...]:
    paths = [path for path, _rows in records]
    known = {source.path: source for source in (*census.production, *census.tests)}
    if not set(paths) <= set(known):
        raise JuliaPathError("LCOV source is outside the bound census")
    missing = sorted({source.path for source in census.production} - set(paths))
    if missing:
        raise JuliaMissingSourceError(
            f"LCOV omits production sources: {missing}; "
            f"verify native mapping and edit {JULIA_NONREPORTABLE_PATH}"
        )
    nonreportable = {source.path for source in census.nonreportable}
    files: list[JuliaFileCoverage] = []
    for path, rows in records:
        if _source(root, root / path, known[path].owner) != known[path]:
            raise JuliaCoverageError(f"LCOV bound source changed: {path}")
        if path in nonreportable:
            if rows:
                raise JuliaExclusionError(
                    f"nonreportable source has executable lines: {path}; "
                    f"edit {JULIA_NONREPORTABLE_PATH}"
                )
            continue
        if known[path].owner == "test":
            continue
        if not rows:
            raise JuliaCoverageError(
                f"reportable source lacks executable line data: {path}; "
                f"verify native mapping and edit {JULIA_NONREPORTABLE_PATH}"
            )
        source_lines = len((root / path).read_bytes().splitlines())
        if rows[-1][0] > source_lines:
            raise JuliaCoverageError(f"LCOV coordinates exceed bound source: {path}")
        files.append(
            JuliaFileCoverage(
                known[path], CoverageCounts(sum(hits > 0 for _line, hits in rows), len(rows), 0, 0)
            )
        )
    return tuple(files)


def parse_lcov_report(raw: bytes, census: JuliaCoverageCensus, root: Path) -> JuliaCoverageReport:
    """Strict pinned-writer LCOV: reject missing lines and every branch data record."""

    records = _records(raw, root)
    files = _production_files(records, census, root)
    counts = sum((file.counts for file in files), CoverageCounts(0, 0, 0, 0))
    return JuliaCoverageReport(files, counts, records)


def load_lcov_report(
    path: Path, census: JuliaCoverageCensus, root: Path
) -> tuple[bytes, JuliaCoverageReport]:
    if path.is_symlink() or not path.is_file():
        raise JuliaCoverageError("Julia raw LCOV is not regular")
    raw = path.read_bytes()
    return raw, parse_lcov_report(raw, census, root)


def semantic_lcov_report(report: JuliaCoverageReport) -> bytes:
    return rfc8785.dumps(
        cast(
            Any,
            {
                "adapter_version": report.adapter_version,
                "files": [{"lines": rows, "path": path} for path, rows in report.exported],
                "limitation": dict(JULIA_LINE_LIMITATION),
            },
        )
    )


def input_fields(census: JuliaCoverageCensus) -> Mapping[str, object]:
    return {
        "julia_coverage_adapter_version": JULIA_ADAPTER_VERSION,
        "julia_coverage_limitation": dict(JULIA_LINE_LIMITATION),
        "julia_coverage_source_census": {
            name: {
                "files": [
                    {"path": row.path} if name == "nonreportable" else asdict(row)
                    for row in getattr(census, name)
                ]
            }
            for name in ("production", "tests", "reportable", "nonreportable")
        },
    }


def project_julia_coverage(
    report: JuliaCoverageReport, engine_ids: Sequence[str]
) -> CoverageContribution:
    contribution = project_language_coverage(
        "julia",
        report,
        engine_ids,
        lambda owner: JuliaMissingSourceError(f"unadmitted Julia engine owner: {owner}"),
    )
    return replace(
        contribution,
        language_total={
            **(contribution.language_total or {}),
            "limitation": dict(JULIA_LINE_LIMITATION),
        },
    )
