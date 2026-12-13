"""Immutable Rust coverage values shared by source census and LLVM normalization."""

from __future__ import annotations

from dataclasses import dataclass

from ..coverage_core.coverage_source import CensusFile, CoverageCounts

RUST_COVERAGE_ADAPTER_VERSION = 1
RUST_LLVM_EXPORT_VERSION = "3.1.0"


@dataclass(frozen=True, slots=True)
class RustCoverageCensus:
    production: tuple[CensusFile, ...]
    tests: tuple[CensusFile, ...]
    reportable: tuple[CensusFile, ...]
    nonreportable: tuple[CensusFile, ...]


@dataclass(frozen=True, slots=True)
class RustFileCoverage:
    source: CensusFile
    counts: CoverageCounts


@dataclass(frozen=True, slots=True)
class RustCoverageReport:
    files: tuple[RustFileCoverage, ...]
    counts: CoverageCounts
    tool_version: str = "unknown"
    format_version: str = RUST_LLVM_EXPORT_VERSION
    adapter_version: int = RUST_COVERAGE_ADAPTER_VERSION
