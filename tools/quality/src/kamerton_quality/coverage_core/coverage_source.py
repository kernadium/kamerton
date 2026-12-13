"""Source analysis and language-neutral coverage aggregation for COV-001."""

from __future__ import annotations

import ast
import io
import re
import tokenize
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, cast

import rfc8785
from coverage.exceptions import NotPython
from coverage.misc import join_regex
from coverage.parser import PythonParser

from ..coverage_dotnet import coverage_dotnet
from ..coverage_evidence.coverage_raw_bindings import CoverageArtifactError, sha256_bytes
from ..coverage_evidence.coverage_raw_reuse import _part_file
from ..source_ownership.source_ownership import SourceOwnershipEntry, owner_for_path

if TYPE_CHECKING:
    from ..coverage_evidence.coverage_raw_reuse import CoveragePart

TYPE_SCAFFOLDING_EXCLUSION_PATTERNS = (
    r"^\s*@(typing\.)?overload$",
    r"^\s*\.\.\.\s*$",
)
_TYPE_SCAFFOLDING_EXCLUSION_REGEX = join_regex(TYPE_SCAFFOLDING_EXCLUSION_PATTERNS)


class CoverageSourceError(ValueError):
    """Carry the stable COV-001 rule for a source-analysis refusal."""

    rule_id = "COV001_INVALID_INPUT"


class InvalidCoverageSourceError(CoverageSourceError):
    """Signal source bytes the pinned Python analysis cannot parse."""


class UnboundCoverageExclusionError(CoverageSourceError):
    """Signal a lexical exclusion outside its exact type-scaffolding shape."""

    rule_id = "COV001_UNBOUND_EXCLUSION"


@dataclass(frozen=True, slots=True)
class CensusFile:
    """Bind one production or test source file to its census identity and owner."""

    path: str
    byte_count: int
    sha256: str
    owner: str


def census_document(files: Sequence[CensusFile]) -> Mapping[str, object]:
    """The canonical document of a census: its files with their size, digest and owner."""
    return {"files": [asdict(file) for file in files]}


def file_identity(
    repository_root: Path, relative: str, error: Callable[[str], Exception], language: str
) -> Mapping[str, object]:
    """Authenticate one regular coverage input; the language's own error names a refusal."""
    path = repository_root / relative
    if path.is_symlink() or not path.is_file():
        raise error(f"{language} coverage input is not regular: {relative}")
    content = path.read_bytes()
    return {"byte_count": len(content), "path": relative, "sha256": sha256_bytes(content)}


@dataclass(frozen=True, slots=True)
class CoverageCounts:
    """Hold exact statement and branch arithmetic for one coverage scope."""

    covered_statements: int
    total_statements: int
    covered_branches: int
    total_branches: int

    def __add__(self, other: CoverageCounts) -> CoverageCounts:
        return CoverageCounts(
            self.covered_statements + other.covered_statements,
            self.total_statements + other.total_statements,
            self.covered_branches + other.covered_branches,
            self.total_branches + other.total_branches,
        )

    @property
    def covered_units(self) -> int:
        return self.covered_statements + self.covered_branches

    @property
    def total_units(self) -> int:
        return self.total_statements + self.total_branches


@dataclass(frozen=True, slots=True)
class CoverageContribution:
    """One validated non-Python language contribution to aggregate evidence."""

    language_id: str
    counts: CoverageCounts
    engine_counts: Mapping[str, CoverageCounts]
    files: tuple[Mapping[str, object], ...]
    owners: tuple[str, ...]
    include_in_aggregate: bool = True
    language_total: Mapping[str, object] | None = None


@dataclass(frozen=True, slots=True)
class ContributionProjection:
    counts: CoverageCounts
    engine_counts: Mapping[str, CoverageCounts]
    files: tuple[Mapping[str, object], ...]
    owners: tuple[str, ...]
    language_totals: tuple[Mapping[str, object], ...]


@dataclass(frozen=True, slots=True)
class CoverageSourceAnalysis:
    """Record the only source-derived facts consumed by the coverage gate."""

    excluded_lines: tuple[int, ...]
    has_coverage_pragma: bool


def _is_ellipsis_only(function: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    body = function.body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and isinstance(body[0].value.value, str)
    ):
        body = body[1:]
    return (
        len(body) == 1
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and body[0].value.value is Ellipsis
    )


def _is_named(expression: ast.expr, *, direct: str, qualified: str) -> bool:
    return (isinstance(expression, ast.Name) and expression.id == direct) or (
        isinstance(expression, ast.Attribute)
        and isinstance(expression.value, ast.Name)
        and expression.value.id == qualified
        and expression.attr == direct
    )


def _authorized_type_scaffolding_lines(tree: ast.Module) -> frozenset[int]:
    authorized: set[int] = set()
    for function in (
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ):
        overloads = [
            decorator
            for decorator in function.decorator_list
            if _is_named(decorator, direct="overload", qualified="typing")
        ]
        if overloads and _is_ellipsis_only(function):
            authorized.update(decorator.lineno for decorator in overloads)
            authorized.add(function.body[-1].lineno)
    for class_node in (node for node in ast.walk(tree) if isinstance(node, ast.ClassDef)):
        if not any(
            _is_named(base, direct="Protocol", qualified="typing") for base in class_node.bases
        ):
            continue
        for function in (
            node
            for node in class_node.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ):
            if _is_ellipsis_only(function):
                authorized.add(function.body[-1].lineno)
    return frozenset(authorized)


def _has_coverage_pragma(source: str) -> bool:
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        return any(
            token.type == tokenize.COMMENT
            and token.string.removeprefix("#")
            .strip()
            .lower()
            .startswith(("pragma: no cover", "pragma: no branch"))
            for token in tokens
        )
    except (IndentationError, tokenize.TokenError) as error:
        raise InvalidCoverageSourceError(str(error)) from error


def analyze_coverage_source(source_path: Path) -> CoverageSourceAnalysis:
    """Return exact lawful exclusions and pragma presence for one Python source file."""

    source = source_path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(source, filename=str(source_path))
    except SyntaxError as error:
        raise InvalidCoverageSourceError(str(error)) from error
    matched = {
        line_number
        for line_number, line in enumerate(source.splitlines(), start=1)
        if any(re.search(pattern, line) for pattern in TYPE_SCAFFOLDING_EXCLUSION_PATTERNS)
    }
    if not matched <= _authorized_type_scaffolding_lines(tree):
        raise UnboundCoverageExclusionError(
            f"unapproved type-scaffolding exclusion in {source_path}"
        )
    parser = PythonParser(
        text=source,
        filename=str(source_path),
        exclude=_TYPE_SCAFFOLDING_EXCLUSION_REGEX,
    )
    try:
        parser.parse_source()
    except NotPython as error:
        raise InvalidCoverageSourceError(str(error)) from error
    return CoverageSourceAnalysis(
        excluded_lines=tuple(sorted(parser.excluded)),
        has_coverage_pragma=_has_coverage_pragma(source),
    )


def exclusions_are_exact(
    raw_excluded_lines: object,
    summary_excluded_count: object,
    expected_excluded_lines: tuple[int, ...],
) -> bool:
    """Return whether raw exclusions exactly equal the authorized parser expansion."""

    expected = list(expected_excluded_lines)
    return (
        isinstance(raw_excluded_lines, list)
        and not any(
            isinstance(line, bool) or not isinstance(line, int) for line in raw_excluded_lines
        )
        and raw_excluded_lines == expected
        and summary_excluded_count == len(expected)
    )


def missing_engine_ids(owners: Sequence[str], engine_ids: Sequence[str]) -> set[str]:
    """Return registered engines absent from the source-owner sequence."""

    owned = {owner.removeprefix("engine:") for owner in owners if owner.startswith("engine:")}
    return set(engine_ids) - owned


def counts_document(counts: CoverageCounts) -> dict[str, int]:
    """Render redundant integer totals used by normalized coverage evidence."""

    return {
        "covered_branches": counts.covered_branches,
        "covered_statements": counts.covered_statements,
        "covered_units": counts.covered_units,
        "total_branches": counts.total_branches,
        "total_statements": counts.total_statements,
        "total_units": counts.total_units,
    }


def semantic_llvm_counts(counts: CoverageCounts) -> dict[str, dict[str, int]]:
    """Render the governed line and branch counts of one LLVM export file or total."""

    return {
        "branches": {"count": counts.total_branches, "covered": counts.covered_branches},
        "lines": {"count": counts.total_statements, "covered": counts.covered_statements},
    }


def census_source_file(
    repository_root: Path,
    path: Path,
    ownership: Sequence[SourceOwnershipEntry],
    owner: str | None = None,
) -> CensusFile:
    """Bind one source file to its census identity and its given or declared owner."""

    content = path.read_bytes()
    relative = path.relative_to(repository_root).as_posix()
    resolved_owner = owner if owner is not None else owner_for_path(relative, ownership)
    return CensusFile(relative, len(content), sha256_bytes(content), resolved_owner)


class OwnedSource(Protocol):
    """A reported source file's repository path and its census owner."""

    @property
    def path(self) -> str: ...

    @property
    def owner(self) -> str: ...


@dataclass(frozen=True, slots=True)
class OwnedFileProjection:
    """Per-engine counts, file rows and owners of one language's reported files."""

    engine_counts: dict[str, CoverageCounts]
    files: tuple[Mapping[str, object], ...]
    owners: tuple[str, ...]


def project_owned_files(
    reported: Sequence[tuple[OwnedSource, CoverageCounts]],
    engine_ids: Sequence[str],
    unknown_owner: Callable[[str], Exception],
) -> OwnedFileProjection:
    """Add each file's counts to its engine owner and render its file row.

    An ``engine:`` owner outside ``engine_ids`` raises the language's own error.
    """

    engine_counts = dict.fromkeys(engine_ids, CoverageCounts(0, 0, 0, 0))
    files: list[Mapping[str, object]] = []
    for source, counts in reported:
        if source.owner.startswith("engine:"):
            engine_id = source.owner.removeprefix("engine:")
            if engine_id not in engine_counts:
                raise unknown_owner(source.owner)
            engine_counts[engine_id] += counts
        files.append(
            {"counts": counts_document(counts), "owner": source.owner, "path": source.path}
        )
    return OwnedFileProjection(
        engine_counts, tuple(files), tuple(source.owner for source, _counts in reported)
    )


class _LanguageFileReport(Protocol):
    @property
    def source(self) -> OwnedSource: ...

    @property
    def counts(self) -> CoverageCounts: ...


class _LanguageCoverageReport(Protocol):
    @property
    def files(self) -> Sequence[_LanguageFileReport]: ...

    @property
    def counts(self) -> CoverageCounts: ...


def project_language_coverage(
    language_id: str,
    report: _LanguageCoverageReport,
    engine_ids: Sequence[str],
    unknown_owner: Callable[[str], Exception],
    *,
    include_in_aggregate: bool = True,
) -> CoverageContribution:
    """Project one language's reported files into shared aggregate and engine ownership rows."""

    projection = project_owned_files(
        tuple((item.source, item.counts) for item in report.files), engine_ids, unknown_owner
    )
    return CoverageContribution(
        language_id,
        report.counts,
        projection.engine_counts,
        projection.files,
        projection.owners,
        include_in_aggregate,
        {"counts": counts_document(report.counts), "language_id": language_id},
    )


def project_dotnet_coverage(
    report: coverage_dotnet.DotnetCoverageReport, engine_ids: Sequence[str]
) -> CoverageContribution:
    def projected_counts(counts: coverage_dotnet.DotnetCoverageCounts) -> CoverageCounts:
        return CoverageCounts(
            counts.covered_statements,
            counts.total_statements,
            counts.covered_branches,
            counts.total_branches,
        )

    projection = project_owned_files(
        tuple((file.source, projected_counts(file.counts)) for file in report.files),
        engine_ids,
        lambda owner: coverage_dotnet.DotnetMissingSourceReportError(
            f"unknown coverage owner {owner}"
        ),
    )
    return CoverageContribution(
        "dotnet",
        projected_counts(report.counts),
        projection.engine_counts,
        projection.files,
        projection.owners,
    )


def merge_contributions(
    contributions: Sequence[CoverageContribution], engine_ids: Sequence[str]
) -> ContributionProjection:
    counts = CoverageCounts(0, 0, 0, 0)
    engines = dict.fromkeys(engine_ids, CoverageCounts(0, 0, 0, 0))
    files: list[Mapping[str, object]] = []
    owners: list[str] = []
    language_totals: list[Mapping[str, object]] = []
    for contribution in contributions:
        files.extend(contribution.files)
        owners.extend(contribution.owners)
        if contribution.language_total is not None:
            language_totals.append(contribution.language_total)
        if not contribution.include_in_aggregate:
            continue
        counts += contribution.counts
        for engine_id, engine_counts in contribution.engine_counts.items():
            engines[engine_id] += engine_counts
    return ContributionProjection(
        counts, engines, tuple(files), tuple(owners), tuple(language_totals)
    )


def semantic_python_report(document: Mapping[str, object]) -> bytes:
    """Project timestamp-free semantic Python coverage bytes."""

    meta = document.get("meta")
    if not isinstance(meta, dict):
        raise CoverageSourceError("raw coverage meta is not an object")
    projected = dict(document)
    projected_meta = dict(meta)
    projected_meta.pop("timestamp", None)
    projected["meta"] = projected_meta
    return rfc8785.dumps(cast(Any, projected))


def source_ownership_manifest(result: Mapping[str, object]) -> tuple[Mapping[str, object], ...]:
    """Render exact path-owner rows from normalized coverage results."""

    files = result.get("files")
    if not isinstance(files, list):
        raise CoverageSourceError("normalized coverage file census is invalid")
    manifest: list[Mapping[str, object]] = []
    for raw_item in files:
        if not isinstance(raw_item, dict):
            raise CoverageSourceError("normalized coverage file is not an object")
        owner, path = raw_item.get("owner"), raw_item.get("path")
        if not isinstance(owner, str) or not isinstance(path, str):
            raise CoverageSourceError("normalized coverage file identity is invalid")
        manifest.append({"owner": owner, "path": path})
    return tuple(manifest)


def part_contribution(
    part: CoveragePart, sources: Sequence[CensusFile], engine_ids: Sequence[str]
) -> CoverageContribution:
    """Reconstruct an authenticated collector projection against the exact current source census."""
    expected = {item.path: item for item in sources}
    files = part.projection.get("files")
    if not isinstance(files, list) or len(files) != len(expected) or not expected:
        raise CoverageArtifactError("coverage part file denominator differs")
    engines = dict.fromkeys(engine_ids, CoverageCounts(0, 0, 0, 0))
    total = CoverageCounts(0, 0, 0, 0)
    rows: list[Mapping[str, object]] = []
    owners: list[str] = []
    seen: set[str] = set()
    for row in files:
        source, counts = _part_file(row, expected, seen)
        total += counts
        owners.append(source.owner)
        if source.owner.startswith("engine:"):
            owner = source.owner.removeprefix("engine:")
            if owner not in engines:
                raise CoverageArtifactError("coverage part engine is not registered")
            engines[owner] += counts
        rows.append({"path": source.path, "owner": source.owner, "counts": counts_document(counts)})
    if total.total_units == 0:
        raise CoverageArtifactError("coverage part denominator is empty")
    included = part.projection.get("include_in_aggregate")
    language = part.projection.get("language_id")
    if type(included) is not bool or not isinstance(language, str):
        raise CoverageArtifactError("coverage part aggregate designation is absent")
    expected_inclusion = {
        "rust": "rust_educational" in engine_ids,
        "cpp": "cpp_hip" in engine_ids,
        "dotnet": True,
        "julia": True,
    }
    if included != expected_inclusion.get(language):
        raise CoverageArtifactError("coverage part aggregate designation differs")
    language_total = part.projection.get("language_total")
    if language_total is not None and not isinstance(language_total, dict):
        raise CoverageArtifactError("coverage part language totals are invalid")
    return CoverageContribution(
        language, total, engines, tuple(rows), tuple(owners), included, language_total
    )


__all__ = [
    "TYPE_SCAFFOLDING_EXCLUSION_PATTERNS",
    "CensusFile",
    "ContributionProjection",
    "CoverageContribution",
    "CoverageCounts",
    "CoverageSourceAnalysis",
    "CoverageSourceError",
    "InvalidCoverageSourceError",
    "OwnedFileProjection",
    "OwnedSource",
    "UnboundCoverageExclusionError",
    "analyze_coverage_source",
    "census_source_file",
    "counts_document",
    "exclusions_are_exact",
    "merge_contributions",
    "missing_engine_ids",
    "part_contribution",
    "project_dotnet_coverage",
    "project_language_coverage",
    "project_owned_files",
    "semantic_llvm_counts",
    "semantic_python_report",
    "source_ownership_manifest",
]
