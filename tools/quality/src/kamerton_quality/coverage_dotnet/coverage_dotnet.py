from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, cast

import rfc8785
from kamerton_build.strict_json import DuplicateJsonKeyError, StrictJsonError, loads_unique_json

from ..coverage_evidence import coverage_raw_bindings
from ..csharp.audit import mask_csharp_non_code
from ..source_ownership.source_ownership import DOTNET_FAMILY_ROOTS
from . import coverage_dotnet_model as _model
from . import coverage_dotnet_toolchain as _toolchain

DotnetCoverageError = _model.DotnetCoverageError
DotnetBranchDataMissingError = _model.DotnetBranchDataMissingError
DotnetMissingSourceReportError = _model.DotnetMissingSourceReportError
DotnetNondeterministicPathError = _model.DotnetNondeterministicPathError
DotnetToolVersionError = _model.DotnetToolVersionError
DotnetUnboundExclusionError = _model.DotnetUnboundExclusionError
DotnetSourceFile = _model.DotnetSourceFile
DotnetCoverageCensus = _model.DotnetCoverageCensus
DotnetCoverageCounts = _model.DotnetCoverageCounts
DotnetFileCoverage = _model.DotnetFileCoverage
DotnetCoverageReport = _model.DotnetCoverageReport

COVERLET_MSBUILD_VERSION = _toolchain.COVERLET_MSBUILD_VERSION
DOTNET_COVERAGE_ADAPTER_VERSION = _model.DOTNET_COVERAGE_ADAPTER_VERSION
DOTNET_NONREPORTABLE_PATH = "spec/coverage/dotnet-nonreportable-files.json"
_LINE_HIDDEN = re.compile(r"^\s*#\s*line\s+hidden\b", flags=re.MULTILINE)
_GENERATED_CODE_ATTRIBUTE = re.compile(r"\bGeneratedCode(?:Attribute)?\b")
_IGNORED_CONTROL_ROOTS = {".git", ".venv", "bin", "build", "obj"}
DOTNET_PRODUCTION_ROOTS = tuple(root for root, _owner in DOTNET_FAMILY_ROOTS)
DOTNET_TEST_PROJECT_ROOTS = (
    "src/dotnet/Kamerton.DataTypes.Tests",
    "src/dotnet/Kamerton.Educational.Tests",
    "src/dotnet/Kamerton.Optimized.Tests",
    "src/dotnet/Kamerton.RandomNumberGeneration.Tests",
    "src/dotnet/Kamerton.TensorPack.Tests",
)
DOTNET_TEST_ROOTS = (
    *DOTNET_TEST_PROJECT_ROOTS,
    "src/dotnet/Kamerton.TestSupport",
)
_OWNERS = dict(DOTNET_FAMILY_ROOTS)
DOTNET_RESTORE_SUFFIXES = (
    ".csproj.nuget.dgspec.json",
    ".csproj.nuget.g.props",
    ".csproj.nuget.g.targets",
    "project.assets.json",
    "project.nuget.cache",
)
DOTNET_RELEASE_SUFFIXES = (".dll", ".pdb")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _source_file(repository_root: Path, path: Path, owner: str) -> DotnetSourceFile:
    content = path.read_bytes()
    relative = path.relative_to(repository_root).as_posix()
    return DotnetSourceFile(relative, len(content), _sha256(content), owner)


def _files_under(repository_root: Path, raw_root: str, owner: str) -> tuple[DotnetSourceFile, ...]:
    root = repository_root / raw_root
    if root.is_symlink() or not root.is_dir():
        raise DotnetMissingSourceReportError(f"missing regular source root {raw_root}")
    files = (
        _source_file(repository_root, candidate, owner)
        for candidate in root.rglob("*.cs")
        if candidate.is_file() and not candidate.is_symlink()
    )
    return tuple(sorted(files, key=lambda item: item.path))


def _load_nonreportable(
    path: Path,
    production: Mapping[str, DotnetSourceFile],
) -> tuple[DotnetSourceFile, ...]:
    return coverage_raw_bindings.load_nonreportable_manifest(
        path, production, DotnetUnboundExclusionError, trailing_newline=True
    )


def require_cov_ownership(decision: Mapping[str, object]) -> None:
    """Bind the .NET production/test roots and ownership map to COV-001."""

    denominator = decision.get("denominator")
    dotnet = denominator.get("csharp_dotnet") if isinstance(denominator, Mapping) else None
    if (
        not isinstance(dotnet, Mapping)
        or dotnet.get("production_roots") != list(DOTNET_PRODUCTION_ROOTS)
        or dotnet.get("test_roots") != list(DOTNET_TEST_ROOTS)
        or dotnet.get("ownership") != _OWNERS
    ):
        raise DotnetMissingSourceReportError(
            "COV .NET ownership or roots differ from the selected collector census"
        )


def build_dotnet_census(
    repository_root: Path,
    nonreportable_path: Path | None = None,
) -> DotnetCoverageCensus:
    production = tuple(
        source
        for root in DOTNET_PRODUCTION_ROOTS
        for source in _files_under(repository_root, root, _OWNERS[root])
    )
    tests = tuple(
        source
        for root in DOTNET_TEST_ROOTS
        for source in _files_under(repository_root, root, "test")
    )
    if not production:
        raise DotnetMissingSourceReportError("the .NET production census is empty")
    _reject_unbound_exclusions(repository_root, production)
    production_by_path = {source.path: source for source in production}
    manifest = nonreportable_path or repository_root / DOTNET_NONREPORTABLE_PATH
    nonreportable = _load_nonreportable(manifest, production_by_path)
    nonreportable_paths = {source.path for source in nonreportable}
    reportable = tuple(source for source in production if source.path not in nonreportable_paths)
    if not reportable:
        raise DotnetMissingSourceReportError("the .NET reportable census is empty")
    return DotnetCoverageCensus(production, tests, reportable, nonreportable)


def msbuild_control_paths(repository_root: Path) -> tuple[Path, ...]:
    controls: list[Path] = []
    for raw_root, directories, names in os.walk(repository_root):
        directories[:] = sorted(set(directories) - _IGNORED_CONTROL_ROOTS)
        root = Path(raw_root)
        controls.extend(
            root / name
            for name in names
            if name == ".editorconfig" or name.lower().endswith((".props", ".rsp", ".targets"))
        )
    return tuple(sorted(controls))


def _mapping(value: object, label: str) -> Mapping[str, object]:
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise DotnetBranchDataMissingError(f"{label} must be an object")
    return cast(Mapping[str, object], value)


def _hits(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise DotnetBranchDataMissingError(f"{label} Hits must be a nonnegative integer")
    return value


def _normalize_document_path(raw_path: str, repository_prefix: str) -> str:
    if not raw_path or "\\" in raw_path or "\0" in raw_path or "//" in raw_path:
        raise DotnetNondeterministicPathError(f"non-PathMap document {raw_path!r}")
    if raw_path.startswith("/"):
        if not raw_path.startswith(repository_prefix):
            raise DotnetNondeterministicPathError(f"foreign absolute document {raw_path!r}")
        normalized = raw_path.removeprefix(repository_prefix)
    else:
        normalized = raw_path.removeprefix("./")
    candidate = PurePosixPath(normalized)
    if (
        not normalized.startswith("src/dotnet/")
        or normalized != candidate.as_posix()
        or ".." in candidate.parts
        or "." in candidate.parts
    ):
        raise DotnetNondeterministicPathError(f"non-PathMap document {raw_path!r}")
    return normalized


def _repository_prefix(repository_root: Path) -> str:
    try:
        canonical_root = repository_root.resolve(strict=True)
    except OSError as error:
        raise DotnetNondeterministicPathError("repository root cannot be authenticated") from error
    if not canonical_root.is_dir():
        raise DotnetNondeterministicPathError("repository root is not a directory")
    return f"{canonical_root.as_posix().rstrip('/')}/"


def _line_counts(lines: object, label: str) -> tuple[int, int]:
    line_map = _mapping(lines, f"{label}.Lines")
    covered = 0
    for line, raw_hits in line_map.items():
        if not line.isdecimal() or line.startswith("0"):
            raise DotnetBranchDataMissingError(f"{label} has invalid line key {line!r}")
        covered += _hits(raw_hits, f"{label}.Lines[{line!r}]") > 0
    return covered, len(line_map)


def _branch_counts(branches: object, label: str) -> tuple[int, int]:
    if not isinstance(branches, list):
        raise DotnetBranchDataMissingError(f"{label}.Branches must be an array")
    covered = 0
    for ordinal, raw_branch in enumerate(branches):
        branch = _mapping(raw_branch, f"{label}.Branches[{ordinal}]")
        covered += _hits(branch.get("Hits"), f"{label}.Branches[{ordinal}]") > 0
    return covered, len(branches)


def _document_counts(raw_document: object, document_path: str) -> DotnetCoverageCounts:
    classes = _mapping(raw_document, document_path)
    statement_covered = statement_total = branch_covered = branch_total = 0
    for class_name, raw_methods in classes.items():
        methods = _mapping(raw_methods, f"{document_path}:{class_name}")
        for method_name, raw_method in methods.items():
            label = f"{document_path}:{class_name}:{method_name}"
            method = _mapping(raw_method, label)
            if "Lines" not in method or "Branches" not in method:
                raise DotnetBranchDataMissingError(f"{label} lacks Lines or Branches")
            covered_lines, total_lines = _line_counts(method["Lines"], label)
            covered_branches, total_branches = _branch_counts(method["Branches"], label)
            statement_covered += covered_lines
            statement_total += total_lines
            branch_covered += covered_branches
            branch_total += total_branches
    return DotnetCoverageCounts(
        statement_covered,
        statement_total,
        branch_covered,
        branch_total,
    )


def _add_counts(left: DotnetCoverageCounts, right: DotnetCoverageCounts) -> DotnetCoverageCounts:
    return DotnetCoverageCounts(
        left.covered_statements + right.covered_statements,
        left.total_statements + right.total_statements,
        left.covered_branches + right.covered_branches,
        left.total_branches + right.total_branches,
    )


def _reported_documents(
    repository_root: Path,
    raw_report: Mapping[str, object],
) -> Mapping[str, DotnetCoverageCounts]:
    repository_prefix = _repository_prefix(repository_root)
    documents: dict[str, DotnetCoverageCounts] = {}
    for module_name, raw_module in raw_report.items():
        module = _mapping(raw_module, f"module {module_name!r}")
        for raw_path, raw_document in module.items():
            path = _normalize_document_path(raw_path, repository_prefix)
            if path in documents:
                raise DotnetNondeterministicPathError(f"duplicate document path {path!r}")
            documents[path] = _document_counts(raw_document, path)
    return documents


def _reject_unbound_exclusions(
    repository_root: Path, production: Sequence[DotnetSourceFile]
) -> None:
    for source in production:
        content = (repository_root / source.path).read_text(encoding="utf-8")
        code = mask_csharp_non_code(content)
        directives = mask_csharp_non_code(content, preserve_directives=True)
        if (
            _LINE_HIDDEN.search(directives)
            or "ExcludeFromCodeCoverage" in code
            or _GENERATED_CODE_ATTRIBUTE.search(code)
        ):
            raise DotnetUnboundExclusionError(f"coverage exclusion in {source.path}")


def _verify_source_identities(
    repository_root: Path, production: Sequence[DotnetSourceFile]
) -> None:
    for source in production:
        path = repository_root / source.path
        if path.is_symlink() or not path.is_file():
            raise DotnetMissingSourceReportError(f"censused source disappeared: {source.path}")
        content = path.read_bytes()
        if len(content) != source.byte_count or _sha256(content) != source.sha256:
            raise DotnetMissingSourceReportError(f"censused source changed: {source.path}")


def verify_coverlet_toolchain(repository_root: Path) -> str:
    try:
        return _toolchain.verify_coverlet_toolchain(repository_root)
    except _toolchain.CoverletToolchainError as error:
        raise DotnetToolVersionError(str(error)) from error


def evaluate_coverlet_report(
    repository_root: Path,
    raw_report: Mapping[str, object],
    production: Sequence[DotnetSourceFile],
) -> DotnetCoverageReport:
    tool_version = verify_coverlet_toolchain(repository_root)
    if not production:
        raise DotnetMissingSourceReportError("the expected .NET source denominator is empty")
    _verify_source_identities(repository_root, production)
    _reject_unbound_exclusions(repository_root, production)
    documents = _reported_documents(repository_root, raw_report)
    expected = {source.path for source in production}
    if set(documents) != expected:
        missing = sorted(expected - set(documents))
        extra = sorted(set(documents) - expected)
        raise DotnetMissingSourceReportError(
            f"report mismatch; missing={missing}, extra={extra}; "
            f"verify compiler mapping and edit {DOTNET_NONREPORTABLE_PATH}"
        )
    totals = DotnetCoverageCounts(0, 0, 0, 0)
    files: list[DotnetFileCoverage] = []
    for source in sorted(production, key=lambda item: item.path):
        counts = documents[source.path]
        totals = _add_counts(totals, counts)
        files.append(DotnetFileCoverage(source, counts))
    return DotnetCoverageReport(tuple(files), totals, tool_version)


def _parse_coverlet_document(raw_bytes: bytes) -> Mapping[str, object]:
    try:
        document = loads_unique_json(raw_bytes.decode("utf-8", errors="strict"))
    except DuplicateJsonKeyError as error:
        raise DotnetBranchDataMissingError(
            str(error).replace("duplicate JSON key", "duplicate JSON member")
        ) from error
    except (UnicodeError, StrictJsonError) as error:
        raise DotnetBranchDataMissingError(str(error)) from error
    return _mapping(document, "Coverlet report")


def semantic_coverlet_report(repository_root: Path, raw_bytes: bytes) -> bytes:
    """Project paths, then canonicalize an adapter-validated Coverlet document."""

    repository_prefix = _repository_prefix(repository_root)
    raw_report = _parse_coverlet_document(raw_bytes)
    projected: dict[str, dict[str, object]] = {}
    seen_paths: set[str] = set()
    for module_name, raw_module in raw_report.items():
        module = _mapping(raw_module, f"module {module_name!r}")
        projected_module: dict[str, object] = {}
        for raw_path, raw_document in module.items():
            path = _normalize_document_path(raw_path, repository_prefix)
            if path in seen_paths:
                raise DotnetNondeterministicPathError(f"duplicate document path {path!r}")
            _document_counts(raw_document, path)
            seen_paths.add(path)
            projected_module[path] = raw_document
        projected[module_name] = projected_module

    try:
        return rfc8785.dumps(cast(Any, projected))
    except rfc8785.CanonicalizationError as error:
        raise DotnetBranchDataMissingError("Coverlet report is not canonicalizable") from error


def load_coverlet_report(
    repository_root: Path,
    report_path: Path,
    production: Sequence[DotnetSourceFile],
) -> tuple[bytes, DotnetCoverageReport]:
    if report_path.is_symlink() or not report_path.is_file():
        raise DotnetMissingSourceReportError(f"missing regular report {report_path}")
    raw_bytes = report_path.read_bytes()
    report = evaluate_coverlet_report(
        repository_root,
        _parse_coverlet_document(raw_bytes),
        production,
    )
    return raw_bytes, report
