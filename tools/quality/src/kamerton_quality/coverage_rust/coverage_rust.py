"""Strict Rust source census and LLVM coverage JSON normalization."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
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
from ..source_ownership.source_ownership import SourceOwnershipEntry
from . import coverage_rust_partial, coverage_rust_roots
from .coverage_rust_types import (
    RUST_COVERAGE_ADAPTER_VERSION,
    RUST_LLVM_EXPORT_VERSION,
    RustCoverageCensus,
    RustCoverageReport,
    RustFileCoverage,
)

RUST_RAW_PATH = coverage_raw_bindings.RUST_RAW_PATH
RUST_RETAINED_NAME = coverage_raw_bindings.RUST_RETAINED_NAME
RUST_NONREPORTABLE_PATH = "spec/coverage/rust-nonreportable-files.json"
RUST_LLVM_EXPORT_TYPE = "llvm.coverage.json.export"
RUST_STANDALONE_TEST_PATTERN = (
    r"(^|/)(rustc/([0-9a-f]+|[0-9]+\.[0-9]+\.[0-9]+)|tests|examples|benches)/|/"
    r"(tests\.rs|[0-9a-zA-Z_-]+[_-]tests\.rs)$"
)
_RUST_CRATES = coverage_rust_roots.BASE_CRATES
RUST_PRODUCTION_ROOTS = tuple(f"src/rust/{crate}/src" for crate in _RUST_CRATES)
_RUST_PREFIX = "src/rust/"
_STANDALONE_TEST = re.compile(RUST_STANDALONE_TEST_PATTERN)
__all__ = [
    "RUST_COVERAGE_ADAPTER_VERSION",
    "RUST_LLVM_EXPORT_VERSION",
    "RustCoverageCensus",
    "RustCoverageReport",
    "RustFileCoverage",
]


class RustCoverageError(ValueError):
    rule_id = "COV001_RUST_BRANCH_DATA_MISSING"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.rule_id}: {message}")


class RustBranchDataMissingError(RustCoverageError):
    rule_id = "COV001_RUST_BRANCH_DATA_MISSING"


class RustMissingSourceReportError(RustCoverageError):
    rule_id = "COV001_RUST_MISSING_SOURCE_REPORT"


class RustNondeterministicPathError(RustCoverageError):
    rule_id = "COV001_RUST_NONDETERMINISTIC_PATH"


class RustStaleRawError(RustCoverageError):
    rule_id = "COV001_RUST_STALE_RAW"


class RustUnboundExclusionError(RustCoverageError):
    rule_id = "COV001_RUST_UNBOUND_EXCLUSION"


def require_raw_absent(repository_root: Path) -> None:
    """Reject a prior Rust report before the protected collection command."""

    raw = repository_root / RUST_RAW_PATH
    if raw.exists() or raw.is_symlink():
        raise RustStaleRawError("Rust coverage output already exists")


def _object(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise RustBranchDataMissingError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _rust_files(repository_root: Path) -> tuple[Path, ...]:
    family_root = repository_root / "src/rust"
    if family_root.is_symlink() or not family_root.is_dir():
        raise RustMissingSourceReportError("missing regular Rust family root")
    build_root = family_root / "target"
    if build_root.is_symlink() or (build_root.exists() and not build_root.is_dir()):
        raise RustNondeterministicPathError("Rust target path is not a regular build directory")
    files: list[Path] = []
    for directory, directories, filenames in family_root.walk():
        if directory == family_root:
            directories[:] = [name for name in directories if name != "target"]
        for name in directories:
            candidate = directory / name
            if candidate.is_symlink():
                raise RustNondeterministicPathError(
                    f"Rust source tree contains symlink {candidate.relative_to(repository_root)}"
                )
        for name in filenames:
            candidate = directory / name
            if candidate.is_symlink() or not candidate.is_file():
                raise RustNondeterministicPathError(
                    "Rust source tree contains nonregular file "
                    f"{candidate.relative_to(repository_root)}"
                )
            if candidate.suffix == ".rs":
                files.append(candidate)
    return tuple(sorted(files, key=lambda path: path.relative_to(repository_root).as_posix()))


def _load_nonreportable(path: Path, production: Mapping[str, CensusFile]) -> tuple[CensusFile, ...]:
    return coverage_raw_bindings.load_nonreportable_manifest(
        path, production, RustUnboundExclusionError, trailing_newline=True
    )


def _scope_selected_census(
    repository_root: Path,
    production: list[CensusFile],
    nonreportable: tuple[CensusFile, ...],
    selected_engines: frozenset[str],
) -> tuple[list[CensusFile], tuple[CensusFile, ...]]:
    selected_prefixes = tuple(
        f"{root}/"
        for root in coverage_rust_partial.selected_production_roots(
            repository_root, selected_engines
        )
    )
    scoped_production = [
        source for source in production if source.path.startswith(selected_prefixes)
    ]
    scoped_nonreportable = tuple(
        source for source in nonreportable if source.path.startswith(selected_prefixes)
    )
    if not scoped_production:
        raise RustMissingSourceReportError("Rust production census is empty")
    return scoped_production, scoped_nonreportable


def build_rust_census(
    repository_root: Path,
    ownership: Sequence[SourceOwnershipEntry],
    nonreportable_path: Path | None = None,
    *,
    selected_engines: frozenset[str] | None = None,
) -> RustCoverageCensus:
    """Build the complete Rust source census and its reportable projection."""

    production: list[CensusFile] = []
    tests: list[CensusFile] = []
    roots = coverage_rust_roots.production_roots(repository_root)
    crates = coverage_rust_roots.crate_names(repository_root)
    for root in roots:
        source_root = repository_root / root
        if source_root.is_symlink() or not source_root.is_dir():
            raise RustMissingSourceReportError(f"missing regular Rust production root: {root}")
    production_prefixes = tuple(f"{root}/" for root in roots)
    crate_prefixes = tuple(f"src/rust/{crate}/" for crate in crates)
    auxiliary_prefixes = (
        tuple(
            str(Path(row["manifest_path"]).parent) + "/"
            for row in coverage_rust_roots.auxiliary_crates(repository_root)
        )
        if crates != coverage_rust_roots.BASE_CRATES
        else ()
    )
    support_prefixes = (
        tuple(f"{root}/" for root in coverage_rust_roots.test_support_roots(repository_root))
        if crates != coverage_rust_roots.BASE_CRATES
        else ()
    )
    for path in _rust_files(repository_root):
        relative = path.relative_to(repository_root).as_posix()
        if not relative.startswith((*crate_prefixes, *support_prefixes, *auxiliary_prefixes)):
            raise RustMissingSourceReportError(
                f"Rust source is outside declared crates: {relative}"
            )
        if _STANDALONE_TEST.search(relative.removeprefix(_RUST_PREFIX)):
            tests.append(census_source_file(repository_root, path, ownership, "test"))
        elif relative.startswith(production_prefixes):
            production.append(census_source_file(repository_root, path, ownership))
        else:
            raise RustMissingSourceReportError(
                f"Rust source is outside declared production or test roots: {relative}"
            )
    if not production:
        raise RustMissingSourceReportError("Rust production census is empty")
    production_by_path = {source.path: source for source in production}
    manifest = nonreportable_path or repository_root / RUST_NONREPORTABLE_PATH
    nonreportable = _load_nonreportable(manifest, production_by_path)
    nonreportable_paths = {source.path for source in nonreportable}
    if selected_engines is not None:
        production, nonreportable = _scope_selected_census(
            repository_root, production, nonreportable, selected_engines
        )
    reportable = tuple(source for source in production if source.path not in nonreportable_paths)
    if not reportable:
        raise RustMissingSourceReportError("Rust reportable census is empty")
    return RustCoverageCensus(tuple(production), tuple(tests), reportable, nonreportable)


def _count(summary: Mapping[str, object], field: str, label: str) -> int:
    value = summary.get(field)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RustBranchDataMissingError(f"{label}.{field} must be a nonnegative integer")
    return value


def _counts(summary: object, label: str) -> CoverageCounts:
    values = _object(summary, label)
    lines = _object(values.get("lines"), f"{label}.lines")
    branches = _object(values.get("branches"), f"{label}.branches")
    result = CoverageCounts(
        _count(lines, "covered", f"{label}.lines"),
        _count(lines, "count", f"{label}.lines"),
        _count(branches, "covered", f"{label}.branches"),
        _count(branches, "count", f"{label}.branches"),
    )
    if (
        result.covered_statements > result.total_statements
        or result.covered_branches > result.total_branches
    ):
        raise RustBranchDataMissingError(f"{label} covered units exceed total units")
    return result


def _normalized_filename(raw_path: object) -> str:
    if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path or "\0" in raw_path:
        raise RustNondeterministicPathError("LLVM filename is not canonical")
    candidate = PurePosixPath(raw_path)
    if (
        candidate.is_absolute()
        or candidate.as_posix() != raw_path
        or any(part in {"", ".", ".."} for part in candidate.parts)
    ):
        raise RustNondeterministicPathError(f"LLVM filename is not canonical: {raw_path!r}")
    return f"{_RUST_PREFIX}{raw_path}"


def _file_coverage(
    raw_file: object,
    reportable: Mapping[str, CensusFile],
    production_paths: frozenset[str],
    test_paths: frozenset[str],
) -> tuple[str, RustFileCoverage]:
    file_document = _object(raw_file, "LLVM file")
    if set(file_document) != {"filename", "summary"}:
        raise RustBranchDataMissingError("LLVM file fields differ")
    path = _normalized_filename(file_document.get("filename"))
    if path in test_paths:
        raise RustUnboundExclusionError(f"standalone Rust test entered report: {path}")
    if path not in production_paths:
        raise RustNondeterministicPathError(f"LLVM filename is outside the Rust census: {path}")
    source = reportable.get(path)
    if source is None:
        raise RustMissingSourceReportError(
            f"listed nonreportable source is executable: {path}; edit {RUST_NONREPORTABLE_PATH}"
        )
    counts = _counts(file_document.get("summary"), f"LLVM file {path}")
    return path, RustFileCoverage(source, counts)


def _file_coverages(
    raw_files: Sequence[object], census: RustCoverageCensus
) -> tuple[tuple[RustFileCoverage, ...], CoverageCounts]:
    reportable = {source.path: source for source in census.reportable}
    production_paths = frozenset(source.path for source in census.production)
    test_paths = frozenset(source.path for source in census.tests)
    files: list[RustFileCoverage] = []
    observed_paths: list[str] = []
    totals = CoverageCounts(0, 0, 0, 0)
    for raw_file in raw_files:
        path, coverage = _file_coverage(raw_file, reportable, production_paths, test_paths)
        observed_paths.append(path)
        files.append(coverage)
        totals += coverage.counts
    if observed_paths != sorted(observed_paths) or len(observed_paths) != len(set(observed_paths)):
        raise RustNondeterministicPathError("LLVM filenames are not unique and sorted")
    missing = sorted(set(reportable) - set(observed_paths))
    if missing:
        raise RustMissingSourceReportError(
            f"LLVM report is missing Rust sources: {missing}; "
            f"verify compiler mapping and edit {RUST_NONREPORTABLE_PATH}"
        )
    return tuple(files), totals


def _validate_report_identity(document: Mapping[str, object], expected_manifest_path: Path) -> str:
    if set(document) != {"cargo_llvm_cov", "data", "type", "version"}:
        raise RustMissingSourceReportError("LLVM coverage export fields differ")
    if (
        document.get("type") != RUST_LLVM_EXPORT_TYPE
        or document.get("version") != RUST_LLVM_EXPORT_VERSION
    ):
        raise RustMissingSourceReportError("LLVM coverage export identity differs")
    raw_identity = document.get("cargo_llvm_cov")
    if not isinstance(raw_identity, dict) or not all(isinstance(key, str) for key in raw_identity):
        raise RustMissingSourceReportError("cargo-llvm-cov identity must be an object")
    cargo_llvm_cov = cast(Mapping[str, object], raw_identity)
    if set(cargo_llvm_cov) != {"manifest_path", "version"}:
        raise RustMissingSourceReportError("cargo-llvm-cov identity fields differ")
    raw_manifest = cargo_llvm_cov.get("manifest_path")
    tool_version = cargo_llvm_cov.get("version")
    if not isinstance(raw_manifest, str) or not isinstance(tool_version, str) or not tool_version:
        raise RustMissingSourceReportError("cargo-llvm-cov identity differs")
    candidate = Path(raw_manifest)
    try:
        valid_manifest = (
            candidate.is_absolute()
            and candidate.resolve(strict=True) == expected_manifest_path.resolve(strict=True)
            and candidate == candidate.resolve(strict=True)
        )
    except (OSError, ValueError) as error:
        raise RustMissingSourceReportError("cargo-llvm-cov manifest path is invalid") from error
    if not valid_manifest:
        raise RustMissingSourceReportError("cargo-llvm-cov manifest path differs")
    return tool_version


def parse_llvm_report(
    document: Mapping[str, object],
    census: RustCoverageCensus,
    expected_manifest_path: Path,
) -> RustCoverageReport:
    """Normalize one pinned LLVM JSON export against the bound reportable census."""

    tool_version = _validate_report_identity(document, expected_manifest_path)
    data = document.get("data")
    if not isinstance(data, list) or len(data) != 1:
        raise RustBranchDataMissingError("LLVM coverage export must contain one data entry")
    entry = _object(data[0], "LLVM data entry")
    raw_files = entry.get("files")
    if not isinstance(raw_files, list):
        raise RustBranchDataMissingError("LLVM file array is absent")
    files, totals = _file_coverages(raw_files, census)
    declared_totals = _counts(entry.get("totals"), "LLVM totals")
    if declared_totals != totals:
        raise RustBranchDataMissingError("LLVM totals differ from per-file sums")
    if totals.total_branches == 0:
        raise RustBranchDataMissingError("Rust aggregate branch denominator is zero")
    return RustCoverageReport(files, totals, tool_version)


def load_llvm_report(
    path: Path,
    census: RustCoverageCensus,
    expected_manifest_path: Path,
) -> tuple[bytes, RustCoverageReport]:
    """Load strict raw JSON bytes and normalize their semantic coverage projection."""

    raw_bytes, document = coverage_raw_bindings.load_raw_json_object(
        path,
        label="Rust LLVM report",
        missing_error=RustMissingSourceReportError,
        invalid_error=RustBranchDataMissingError,
    )
    return raw_bytes, parse_llvm_report(document, census, expected_manifest_path)


def semantic_llvm_report(report: RustCoverageReport) -> bytes:
    """Render only governed, workspace-independent LLVM coverage evidence."""

    return rfc8785.dumps(
        {
            "adapter_version": report.adapter_version,
            "cargo_llvm_cov_version": report.tool_version,
            "files": [
                {
                    "filename": item.source.path.removeprefix(_RUST_PREFIX),
                    "summary": semantic_llvm_counts(item.counts),
                }
                for item in report.files
            ],
            "totals": semantic_llvm_counts(report.counts),
            "type": RUST_LLVM_EXPORT_TYPE,
            "version": report.format_version,
        }
    )


def project_rust_coverage(
    report: RustCoverageReport,
    engine_ids: Sequence[str],
    *,
    include_in_aggregate: bool,
) -> CoverageContribution:
    """Project normalized Rust files into shared aggregate and engine ownership rows."""

    return project_language_coverage(
        "rust",
        report,
        engine_ids,
        lambda owner: RustMissingSourceReportError(f"unknown Rust coverage owner {owner}"),
        include_in_aggregate=include_in_aggregate,
    )
