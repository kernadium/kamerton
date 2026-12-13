"""The integrity audit's findings on the files a change touched."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Protocol, cast

from ..coverage_execution.coverage_execution_commands import (
    default_coverage_paths as _coverage_arguments,
)
from ..csharp.audit import csharp_admitted_suppressions
from ..gate_registry import (
    QualityComponent,
    load_engine_ids,
    load_json_object,
    validate_quality_registry,
)
from ..registry_values import SourceFinding, finding_guidance
from ..shell_tripwire import ShellFinding
from ..source_audit.source_audit_cpp import CONTROL_PATHS as _CPP_CONTROL_PATHS
from ..source_audit.source_audit_cpp import cpp_admitted_suppressions
from ..source_audit.source_audit_rust import rust_admitted_suppressions
from ..source_ownership.source_ownership_roots import CPP_SOURCE_SUFFIXES
from ..test_contracts.cpp_test_contract import cpp_tolerance_annotations
from .checker_registry import IntegrityFindings, collect_integrity_findings

_TEST_FINDING_PATH = re.compile(r"^(.*?):\d+: TEST_")


def select_changed(
    findings: IntegrityFindings, repository_root: Path, changed: Sequence[str]
) -> tuple[str, ...]:
    """The findings on the changed files, rendered for the report."""
    wanted = {(repository_root / name).resolve() for name in changed}
    located: list[SourceFinding | ShellFinding] = [*findings.source, *findings.shell]
    rendered = [
        finding.render(repository_root) for finding in located if finding.path.resolve() in wanted
    ]
    for finding in findings.tests:
        match = _TEST_FINDING_PATH.match(finding)
        if match is not None and Path(match.group(1)).resolve() in wanted:
            rendered.append(f"{finding}. {finding_guidance('TEST_CONTRACT')}")
    return tuple(rendered)


# The C++ suffixes are the audits' own list, so a suffix they read cannot be missed here.
_SUFFIX_LANGUAGE = {
    ".py": "python",
    ".cs": "csharp",
    ".rs": "rust",
    ".jl": "julia",
    ".mojo": "mojo",
    **dict.fromkeys(CPP_SOURCE_SUFFIXES, "cpp"),
}
_UNAUDITED_SUFFIXES = frozenset({".mjs", ".js", ".ts", ".sh", ".bash"})
_NOT_AUDITED_FOLDERS = ("vendor/",)


def _language(name: str) -> str | None:
    """The audited language of a file; a C or header file under src/mojo belongs to Mojo."""
    language = _SUFFIX_LANGUAGE.get(Path(name).suffix)
    return "mojo" if language == "cpp" and name.startswith("src/mojo/") else language


def changed_languages(changed: Sequence[str]) -> frozenset[str]:
    """The languages whose audits the changed files need."""
    return frozenset(language for name in changed if (language := _language(name)) is not None)


def _audited_roots(
    components: Sequence[QualityComponent], decision: Mapping[str, object]
) -> tuple[str, ...]:
    """Every folder an audit reads: the component folders, the Python roots, and the language
    folders under src/ that hold them."""
    python = cast(
        Mapping[str, object], cast(Mapping[str, object], decision["denominator"])["python"]
    )
    roots = {
        *(component.path.as_posix() for component in components),
        *cast(list[str], python["production_roots"]),
        *cast(list[str], python["test_roots"]),
    }
    roots |= {"/".join(root.split("/")[:2]) for root in roots if root.startswith("src/")}
    return tuple(sorted(roots))


def unaudited_findings(
    changed: Sequence[str], components: Sequence[QualityComponent], decision: Mapping[str, object]
) -> tuple[str, ...]:
    """Changed code files of an audited language that lie in no audited folder."""
    roots = _audited_roots(components, decision)
    return tuple(
        f"{name}: UNAUDITED_ROOT: no source audit reads a {_language(name)} file in this folder. "
        "Fix: register its folder as a quality component, or move the file into one."
        for name in changed
        if _language(name) is not None
        and not name.startswith(_NOT_AUDITED_FOLDERS)
        and not any(name.startswith(root.rstrip("/") + "/") for root in roots)
    )


def unaudited_kind_notices(changed: Sequence[str]) -> tuple[str, ...]:
    """Changed code files of a kind no source audit reads, reported and not failed."""
    return tuple(
        f"{name}: UNAUDITED_KIND: no source audit or test-contract check reads "
        f"{Path(name).suffix} files"
        for name in changed
        if Path(name).suffix in _UNAUDITED_SUFFIXES and not name.startswith(_NOT_AUDITED_FOLDERS)
    )


def _changed_language_files(
    repository_root: Path, changed: Sequence[str], language: str
) -> tuple[Path, ...]:
    return tuple(
        (repository_root / name).resolve()
        for name in changed
        if _language(name) == language
        and not name.startswith(_NOT_AUDITED_FOLDERS)
        and (
            language != "cpp"
            or (name not in _CPP_CONTROL_PATHS and not name.startswith("src/cpp/test/vendor/"))
        )
        and (repository_root / name).is_file()
    )


class _Renderable(Protocol):
    def render(self, root: Path) -> str: ...


def _changed_rendered_notices(
    repository_root: Path,
    changed: Sequence[str],
    language: str,
    prefix: str,
    collect: Callable[[Sequence[Path]], Sequence[_Renderable]],
) -> tuple[str, ...]:
    files = _changed_language_files(repository_root, changed, language)
    if not files:
        return ()
    resolved_root = repository_root.resolve()
    return tuple(f"{prefix}: {item.render(resolved_root)}" for item in collect(files))


def tolerance_annotation_notices(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """List every C++ // Tolerance: annotation on changed files so reviewers see every one."""
    return _changed_rendered_notices(
        repository_root, changed, "cpp", "TEST_TOLERANCE_ANNOTATION", cpp_tolerance_annotations
    )


def csharp_suppression_notices(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """List every admitted C# unused-code [SuppressMessage] on changed files."""
    return _changed_rendered_notices(
        repository_root,
        changed,
        "csharp",
        "CSHARP_ADMITTED_SUPPRESSION",
        csharp_admitted_suppressions,
    )


def rust_suppression_notices(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """List every admitted Rust dead_code or unreachable_pub #[expect] on changed files."""
    return _changed_rendered_notices(
        repository_root, changed, "rust", "RUST_ADMITTED_SUPPRESSION", rust_admitted_suppressions
    )


def cpp_suppression_notices(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """List every admitted C++ unused-code suppression on changed files."""
    return _changed_rendered_notices(
        repository_root, changed, "cpp", "CPP_ADMITTED_SUPPRESSION", cpp_admitted_suppressions
    )


def admitted_suppression_notices(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """List every admitted C#, Rust, and C++ unused-code suppression on changed files."""
    return (
        *csharp_suppression_notices(repository_root, changed),
        *rust_suppression_notices(repository_root, changed),
        *cpp_suppression_notices(repository_root, changed),
    )


def findings_on_changed_files(repository_root: Path, changed: Sequence[str]) -> tuple[str, ...]:
    """The integrity findings on the changed files, from the audits of their languages only.

    A change of no file reads nothing; a Python-only change needs no Julia runtime.
    """
    languages = changed_languages(changed)
    if not languages:
        return ()
    paths = _coverage_arguments(repository_root)
    components = validate_quality_registry(paths.quality_registry_path, repository_root)
    decision = load_json_object(paths.decision_path)
    findings = collect_integrity_findings(
        repository_root,
        components,
        load_engine_ids(paths.engine_registry_path),
        decision,
        languages,
    )
    return (
        *unaudited_findings(changed, components, decision),
        *select_changed(findings, repository_root, changed),
    )
