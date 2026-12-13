"""COV C++ census and LLVM normalization; diagnostic HOST tests are not production."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import cast

import rfc8785

from ..coverage_core.coverage_source import (
    CensusFile,
    CoverageContribution,
    CoverageCounts,
    census_source_file,
    project_language_coverage,
    semantic_llvm_counts,
)
from ..coverage_evidence import coverage_raw_bindings
from ..source_ownership.source_ownership import (
    CPP_PRODUCTION_ROOTS,
    CPP_TEST_ROOTS,
    SourceOwnershipEntry,
)
from ..source_ownership.source_ownership import classify_source_path as _classification
from ..source_ownership.source_ownership_roots import (
    hardware_limits_source_kind,
    hardware_limits_source_paths,
    is_cpp_system_header,
    regular_cpp_source_files,
)

CPP_COVERAGE_ADAPTER_VERSION = 1
CPP_RAW_PATH = coverage_raw_bindings.CPP_RAW_PATH
CPP_RETAINED_NAME = coverage_raw_bindings.CPP_RETAINED_NAME
CPP_NONREPORTABLE_PATH = "spec/coverage/cpp-nonreportable-files.json"
CPP_LLVM_EXPORT_TYPE = "llvm.coverage.json.export"
CPP_LLVM_EXPORT_VERSION = "3.1.0"
CPP_FAMILY_ROOT = "src/cpp"
_TOP_LEVEL_FIELDS = frozenset({"data", "type", "version"})
_DATA_ENTRY_FIELDS = frozenset({"files", "totals"})
_FILE_FIELDS = frozenset({"filename", "summary"})
_SUMMARY_FIELDS: Mapping[str, frozenset[str]] = {
    "branches": frozenset({"count", "covered", "notcovered", "percent"}),
    "functions": frozenset({"count", "covered", "percent"}),
    "instantiations": frozenset({"count", "covered", "percent"}),
    "lines": frozenset({"count", "covered", "percent"}),
    "mcdc": frozenset({"count", "covered", "notcovered", "percent"}),
    "regions": frozenset({"count", "covered", "notcovered", "percent"}),
}


class CppCoverageError(ValueError):
    rule_id = "COV001_CPP_BRANCH_DATA_MISSING"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.rule_id}: {message}")


class CppBranchDataMissingError(CppCoverageError):
    rule_id = "COV001_CPP_BRANCH_DATA_MISSING"


class CppMissingSourceReportError(CppCoverageError):
    rule_id = "COV001_CPP_MISSING_SOURCE_REPORT"


class CppNondeterministicPathError(CppCoverageError):
    rule_id = "COV001_CPP_NONDETERMINISTIC_PATH"


class CppStaleRawError(CppCoverageError):
    rule_id = "COV001_CPP_STALE_RAW"


class CppUnboundExclusionError(CppCoverageError):
    rule_id = "COV001_CPP_UNBOUND_EXCLUSION"


@dataclass(frozen=True, slots=True)
class CppCoverageCensus:
    production: tuple[CensusFile, ...]
    tests: tuple[CensusFile, ...]
    reportable: tuple[CensusFile, ...]
    nonreportable: tuple[CensusFile, ...]


@dataclass(frozen=True, slots=True)
class CppFileCoverage:
    source: CensusFile
    counts: CoverageCounts


@dataclass(frozen=True, slots=True)
class CppCoverageReport:
    """Reportable production files, their language total, and every exported workspace file."""

    files: tuple[CppFileCoverage, ...]
    counts: CoverageCounts
    exported: tuple[tuple[str, CoverageCounts], ...] = ()
    format_version: str = CPP_LLVM_EXPORT_VERSION
    adapter_version: int = CPP_COVERAGE_ADAPTER_VERSION


def require_raw_absent(repository_root: Path) -> None:
    """Reject a prior C++ export before the protected collection command."""

    raw = repository_root / CPP_RAW_PATH
    if raw.exists() or raw.is_symlink():
        raise CppStaleRawError("C++ coverage output already exists")


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise CppBranchDataMissingError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _exact(value: object, fields: frozenset[str], label: str) -> Mapping[str, object]:
    document = _object(value, label)
    if frozenset(document) != fields:
        raise CppBranchDataMissingError(f"{label} fields differ")
    return document


def _cpp_files(repository_root: Path) -> tuple[Path, ...]:
    family_root = repository_root / CPP_FAMILY_ROOT
    if family_root.is_symlink() or not family_root.is_dir():
        raise CppMissingSourceReportError("missing regular C++ family root")
    try:
        files = tuple(regular_cpp_source_files(family_root))
    except ValueError as error:
        raise CppNondeterministicPathError(str(error)) from error
    try:
        production, tests = hardware_limits_source_paths(repository_root)
    except ValueError as error:
        raise CppMissingSourceReportError(str(error)) from error
    return tuple(sorted((*files, *production, *tests)))


def load_nonreportable(path: Path, production: Mapping[str, CensusFile]) -> tuple[CensusFile, ...]:
    """Resolve canonical compiler-nonreportable path membership against the live census."""

    return coverage_raw_bindings.load_nonreportable_manifest(
        path, production, CppUnboundExclusionError, trailing_newline=False
    )


def build_cpp_census(
    repository_root: Path,
    ownership: Sequence[SourceOwnershipEntry],
    nonreportable_path: Path | None = None,
) -> CppCoverageCensus:
    """Build the complete C++ source census and its compiler-reportable projection."""

    for root in (*CPP_PRODUCTION_ROOTS, *CPP_TEST_ROOTS):
        declared = repository_root / root
        if declared.is_symlink() or not declared.is_dir():
            raise CppMissingSourceReportError(f"missing regular C++ root: {root}")
    production: list[CensusFile] = []
    tests: list[CensusFile] = []
    for path in _cpp_files(repository_root):
        relative = path.relative_to(repository_root).as_posix()
        kind = _classification(
            relative, CPP_PRODUCTION_ROOTS, CPP_TEST_ROOTS
        ) or hardware_limits_source_kind(relative)
        if kind is None:
            raise CppMissingSourceReportError(f"C++ source is outside declared roots: {relative}")
        if kind == "test":
            tests.append(census_source_file(repository_root, path, ownership, "test"))
        else:
            production.append(census_source_file(repository_root, path, ownership))
    if not production:
        raise CppMissingSourceReportError("C++ production census is empty")
    manifest = nonreportable_path or repository_root / CPP_NONREPORTABLE_PATH
    nonreportable = load_nonreportable(manifest, {source.path: source for source in production})
    listed = {source.path for source in nonreportable}
    reportable = tuple(source for source in production if source.path not in listed)
    if not reportable:
        raise CppMissingSourceReportError("C++ reportable census is empty")
    return CppCoverageCensus(tuple(production), tuple(tests), reportable, nonreportable)


def _count(row: Mapping[str, object], field: str, label: str) -> int:
    value = row[field]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CppBranchDataMissingError(f"{label}.{field} must be a nonnegative integer")
    return value


def _counts(summary: object, label: str) -> CoverageCounts:
    document = _exact(summary, frozenset(_SUMMARY_FIELDS), label)
    rows = {
        name: _exact(document[name], fields, f"{label}.{name}")
        for name, fields in _SUMMARY_FIELDS.items()
    }
    lines, branches = rows["lines"], rows["branches"]
    result = CoverageCounts(
        _count(lines, "covered", f"{label}.lines"),
        _count(lines, "count", f"{label}.lines"),
        _count(branches, "covered", f"{label}.branches"),
        _count(branches, "count", f"{label}.branches"),
    )
    uncovered = _count(branches, "notcovered", f"{label}.branches")
    if (
        result.covered_statements > result.total_statements
        or result.covered_branches > result.total_branches
        or uncovered != result.total_branches - result.covered_branches
    ):
        raise CppBranchDataMissingError(f"{label} covered units exceed or contradict total units")
    return result


def _relative_filename(raw_path: object, workspace_prefix: str) -> str:
    if not isinstance(raw_path, str) or "\\" in raw_path or "\0" in raw_path:
        raise CppNondeterministicPathError("LLVM filename is not canonical")
    if not raw_path.startswith(workspace_prefix):
        raise CppNondeterministicPathError(f"LLVM filename is outside the workspace: {raw_path!r}")
    relative = raw_path.removeprefix(workspace_prefix)
    candidate = PurePosixPath(relative)
    if (
        not relative
        or candidate.is_absolute()
        or candidate.as_posix() != relative
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise CppNondeterministicPathError(f"LLVM filename is not canonical: {raw_path!r}")
    return relative


def _exported_files(
    raw_files: Sequence[object],
    census: CppCoverageCensus,
    workspace_prefix: str,
    repository_root: Path,
) -> tuple[tuple[CppFileCoverage, ...], tuple[tuple[str, CoverageCounts], ...], CoverageCounts]:
    reportable = {source.path: source for source in census.reportable}
    production_paths = frozenset(source.path for source in census.production)
    test_paths = frozenset(source.path for source in census.tests)
    files: list[CppFileCoverage] = []
    exported: list[tuple[str, CoverageCounts]] = []
    system_headers = CoverageCounts(0, 0, 0, 0)
    for raw_file in raw_files:
        document = _exact(raw_file, _FILE_FIELDS, "LLVM file")
        if is_cpp_system_header(
            document["filename"], workspace_prefix, repository_root=repository_root
        ):
            # A non-owned system-header mapping joins only the LLVM totals cross-check.
            label = f"LLVM system header {document['filename']}"
            system_headers += _counts(document["summary"], label)
            continue
        path = _relative_filename(document["filename"], workspace_prefix)
        counts = _counts(document["summary"], f"LLVM file {path}")
        exported.append((path, counts))
        if path in test_paths:
            continue
        if path not in production_paths:
            raise CppNondeterministicPathError(f"LLVM filename is outside the C++ census: {path}")
        source = reportable.get(path)
        if source is None:
            raise CppMissingSourceReportError(
                f"listed nonreportable source is executable: {path}; edit {CPP_NONREPORTABLE_PATH}"
            )
        files.append(CppFileCoverage(source, counts))
    names = [path for path, _counts_value in exported]
    if names != sorted(names) or len(names) != len(set(names)):
        raise CppNondeterministicPathError("LLVM filenames are not unique and sorted")
    missing = sorted(set(reportable) - {item.source.path for item in files})
    if missing:
        raise CppMissingSourceReportError(
            f"LLVM report is missing C++ sources: {missing}; "
            f"verify compiler mapping and edit {CPP_NONREPORTABLE_PATH}"
        )
    return tuple(files), tuple(exported), system_headers


def parse_llvm_report(
    document: Mapping[str, object], census: CppCoverageCensus, repository_root: Path
) -> CppCoverageReport:
    """Normalize one pinned ``llvm-cov export`` document against the bound C++ census."""

    if frozenset(document) != _TOP_LEVEL_FIELDS:
        raise CppMissingSourceReportError("LLVM coverage export fields differ")
    if document["type"] != CPP_LLVM_EXPORT_TYPE or document["version"] != CPP_LLVM_EXPORT_VERSION:
        raise CppMissingSourceReportError("LLVM coverage export identity differs")
    data = document["data"]
    if not isinstance(data, list) or len(data) != 1:
        raise CppBranchDataMissingError("LLVM coverage export must contain one data entry")
    entry = _exact(data[0], _DATA_ENTRY_FIELDS, "LLVM data entry")
    raw_files = entry["files"]
    if not isinstance(raw_files, list):
        raise CppBranchDataMissingError("LLVM file array is absent")
    workspace_prefix = f"{repository_root.resolve(strict=True).as_posix()}/"
    files, exported, system_headers = _exported_files(
        raw_files, census, workspace_prefix, repository_root
    )
    declared = _counts(entry["totals"], "LLVM totals")
    if declared != sum((counts for _path, counts in exported), system_headers):
        raise CppBranchDataMissingError("LLVM totals differ from per-file sums")
    language = sum((item.counts for item in files), CoverageCounts(0, 0, 0, 0))
    if language.total_branches == 0:
        raise CppBranchDataMissingError("C++ reportable branch denominator is zero")
    return CppCoverageReport(files, language, exported)


def load_llvm_report(
    path: Path, census: CppCoverageCensus, repository_root: Path
) -> tuple[bytes, CppCoverageReport]:
    """Load strict raw JSON bytes and normalize their semantic coverage projection."""

    raw_bytes, document = coverage_raw_bindings.load_raw_json_object(
        path,
        label="C++ LLVM report",
        missing_error=CppMissingSourceReportError,
        invalid_error=CppBranchDataMissingError,
    )
    return raw_bytes, parse_llvm_report(document, census, repository_root)


def semantic_llvm_report(report: CppCoverageReport) -> bytes:
    """Render only governed, workspace-independent C++ coverage evidence."""

    totals = sum((counts for _path, counts in report.exported), CoverageCounts(0, 0, 0, 0))
    return rfc8785.dumps(
        {
            "adapter_version": report.adapter_version,
            "files": [
                {"filename": path, "summary": semantic_llvm_counts(counts)}
                for path, counts in report.exported
            ],
            "totals": semantic_llvm_counts(totals),
            "type": CPP_LLVM_EXPORT_TYPE,
            "version": report.format_version,
        }
    )


def project_cpp_coverage(
    report: CppCoverageReport,
    engine_ids: Sequence[str],
    *,
    include_in_aggregate: bool,
) -> CoverageContribution:
    """Project reportable C++ files into shared aggregate and engine ownership rows."""

    return project_language_coverage(
        "cpp",
        report,
        engine_ids,
        lambda owner: CppMissingSourceReportError(f"unknown C++ coverage owner {owner}"),
        include_in_aggregate=include_in_aggregate,
    )


__all__ = [
    "CPP_COVERAGE_ADAPTER_VERSION",
    "CPP_LLVM_EXPORT_TYPE",
    "CPP_LLVM_EXPORT_VERSION",
    "CPP_NONREPORTABLE_PATH",
    "CPP_PRODUCTION_ROOTS",
    "CPP_RAW_PATH",
    "CPP_RETAINED_NAME",
    "CPP_TEST_ROOTS",
    "CppBranchDataMissingError",
    "CppCoverageCensus",
    "CppCoverageError",
    "CppCoverageReport",
    "CppFileCoverage",
    "CppMissingSourceReportError",
    "CppNondeterministicPathError",
    "CppStaleRawError",
    "CppUnboundExclusionError",
    "build_cpp_census",
    "load_llvm_report",
    "load_nonreportable",
    "parse_llvm_report",
    "project_cpp_coverage",
    "require_raw_absent",
    "semantic_llvm_report",
]
