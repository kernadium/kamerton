"""Typed .NET source/report records and stable coverage-rule exception identities."""

from __future__ import annotations

from dataclasses import dataclass

DOTNET_COVERAGE_ADAPTER_VERSION = 1


class DotnetCoverageError(ValueError):
    rule_id = "COV001_DOTNET_BRANCH_DATA_MISSING"

    def __init__(self, message: str) -> None:
        super().__init__(f"{self.rule_id}: {message}")


class DotnetBranchDataMissingError(DotnetCoverageError):
    rule_id = "COV001_DOTNET_BRANCH_DATA_MISSING"


class DotnetMissingSourceReportError(DotnetCoverageError):
    rule_id = "COV001_DOTNET_MISSING_SOURCE_REPORT"


class DotnetNondeterministicPathError(DotnetCoverageError):
    rule_id = "COV001_DOTNET_NONDETERMINISTIC_PATH"


class DotnetToolVersionError(DotnetCoverageError):
    rule_id = "COV001_DOTNET_TOOL_VERSION"


class DotnetUnboundExclusionError(DotnetCoverageError):
    rule_id = "COV001_DOTNET_UNBOUND_EXCLUSION"


@dataclass(frozen=True, slots=True)
class DotnetSourceFile:
    path: str
    byte_count: int
    sha256: str
    owner: str


@dataclass(frozen=True, slots=True)
class DotnetCoverageCensus:
    production: tuple[DotnetSourceFile, ...]
    tests: tuple[DotnetSourceFile, ...]
    reportable: tuple[DotnetSourceFile, ...]
    nonreportable: tuple[DotnetSourceFile, ...]


@dataclass(frozen=True, slots=True)
class DotnetCoverageCounts:
    covered_statements: int
    total_statements: int
    covered_branches: int
    total_branches: int

    @property
    def covered_units(self) -> int:
        return self.covered_statements + self.covered_branches

    @property
    def total_units(self) -> int:
        return self.total_statements + self.total_branches


@dataclass(frozen=True, slots=True)
class DotnetFileCoverage:
    source: DotnetSourceFile
    counts: DotnetCoverageCounts


@dataclass(frozen=True, slots=True)
class DotnetCoverageReport:
    files: tuple[DotnetFileCoverage, ...]
    counts: DotnetCoverageCounts
    tool_version: str
    adapter_version: int = DOTNET_COVERAGE_ADAPTER_VERSION
