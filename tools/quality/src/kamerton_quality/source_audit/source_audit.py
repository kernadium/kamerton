"""Protected source budgets and readable-identifier enforcement."""

from __future__ import annotations

import argparse
import ast
import io
import os
import re
import subprocess
import tokenize
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path

from kamerton_smoke.process import selected_executable

from ..gate_registry import SourceBudgets, require_comparison_ref
from ..registry_values import SourceFinding
from .source_audit_spans import python_code_line_numbers, python_source_spans
from .source_exceptions import (
    apply_source_exceptions,
    hash_comments,
    read_source_exceptions,
    regular_source_paths,
)

_TYPE_IGNORE_SUPPRESSION = re.compile(
    r"type:\s*ignore\[[a-z0-9-]+(?:\s*,\s*[a-z0-9-]+)*\]"
    r"\s+#\s*negative control:\s+\S.*\Z"
)


class _IdentifierVisitor(ast.NodeVisitor):
    def __init__(self, source_path: Path) -> None:
        self.source_path = source_path
        self.findings: list[SourceFinding] = []

    def _check(self, identifier: str, line_number: int) -> None:
        if len(identifier) == 1 and identifier.isalpha():
            self.findings.append(
                SourceFinding(
                    self.source_path,
                    line_number,
                    "SOURCE_SINGLE_CHARACTER_IDENTIFIER",
                    f"single-character identifier {identifier!r} is forbidden",
                )
            )

    def visit_Name(self, syntax_node: ast.Name) -> None:
        self._check(syntax_node.id, syntax_node.lineno)

    def visit_arg(self, syntax_node: ast.arg) -> None:
        self._check(syntax_node.arg, syntax_node.lineno)

    def visit_Attribute(self, syntax_node: ast.Attribute) -> None:
        self._check(syntax_node.attr, syntax_node.lineno)
        self.generic_visit(syntax_node)

    def visit_FunctionDef(self, syntax_node: ast.FunctionDef) -> None:
        self._check(syntax_node.name, syntax_node.lineno)
        self.generic_visit(syntax_node)

    def visit_AsyncFunctionDef(self, syntax_node: ast.AsyncFunctionDef) -> None:
        self._check(syntax_node.name, syntax_node.lineno)
        self.generic_visit(syntax_node)

    def visit_ClassDef(self, syntax_node: ast.ClassDef) -> None:
        self._check(syntax_node.name, syntax_node.lineno)
        self.generic_visit(syntax_node)


def python_source_paths(roots: Iterable[Path]) -> tuple[Path, ...]:
    return regular_source_paths(roots, "*.py")


def audit_python_file(source_path: Path, budgets: SourceBudgets) -> list[SourceFinding]:
    findings: list[SourceFinding] = []
    source = source_path.read_text(encoding="utf-8")
    findings.extend(_suppression_findings(source_path, source))
    try:
        tree = ast.parse(source, filename=str(source_path))
        spans = python_source_spans(source_path)
        code_lines = python_code_line_numbers(source)
    except SyntaxError as error:
        return [
            SourceFinding(
                source_path,
                error.lineno or 1,
                "SOURCE_PYTHON_SYNTAX",
                error.msg,
            )
        ]
    line_count = len(code_lines)
    if line_count > budgets.source_lines:
        findings.append(
            SourceFinding(
                source_path,
                code_lines[budgets.source_lines],
                "SOURCE_MODULE_SIZE",
                f"source has {line_count} code lines; budget is {budgets.source_lines}",
            )
        )
    visitor = _IdentifierVisitor(source_path)
    visitor.visit(tree)
    findings.extend(visitor.findings)
    for span in spans:
        code_count = sum(
            span.line_number <= line < span.line_number + span.line_count for line in code_lines
        )
        if span.kind == "function" and code_count > budgets.function_lines:
            findings.append(
                SourceFinding(
                    source_path,
                    span.line_number,
                    "SOURCE_FUNCTION_SIZE",
                    f"function {span.name!r} has {code_count} code lines; "
                    f"budget is {budgets.function_lines}",
                )
            )
        if span.kind == "function" and span.complexity > budgets.mccabe:
            findings.append(
                SourceFinding(
                    source_path,
                    span.line_number,
                    "SOURCE_COMPLEXITY",
                    f"function {span.name!r} complexity is {span.complexity}; "
                    f"budget is {budgets.mccabe}",
                )
            )
        if span.kind == "class" and code_count > budgets.class_lines:
            findings.append(
                SourceFinding(
                    source_path,
                    span.line_number,
                    "SOURCE_CLASS_SIZE",
                    f"class {span.name!r} has {code_count} code lines; "
                    f"budget is {budgets.class_lines}",
                )
            )
    return apply_source_exceptions(
        source_path,
        findings,
        hash_comments(source),
        ((span.kind, span.line_number) for span in spans),
        native_language="python",
    )


def _suppression_findings(source_path: Path, source: str) -> list[SourceFinding]:
    forbidden = ("noqa", "type: ignore", "pragma: no cover", "pragma: no branch")
    negative_control = any(part in {"tests", "witnesses"} for part in source_path.parts)
    findings: list[SourceFinding] = []
    try:
        tokens = tokenize.generate_tokens(io.StringIO(source).readline)
        for token in tokens:
            lowered = token.string.removeprefix("#").strip().lower()
            valid = _TYPE_IGNORE_SUPPRESSION.fullmatch(lowered)
            if (
                token.type == tokenize.COMMENT
                and any(item in lowered for item in forbidden)
                and (valid is None or not negative_control)
            ):
                findings.append(
                    SourceFinding(
                        source_path,
                        token.start[0],
                        "SOURCE_SUPPRESSION_FORBIDDEN",
                        "only marked type-ignore negative controls are allowed in tests/witnesses",
                    )
                )
    except IndentationError, tokenize.TokenError:
        return findings
    return findings


PACKAGE_GETATTR_RULE = "SOURCE_PACKAGE_GETATTR"
# Every Python root the checkers scan: the canonical reference (source, tests, witnesses), every
# tool, every Python engine and the repository tests. Not limited to the budgeted COV-001 roots.
PACKAGE_GETATTR_ROOTS = ("canonical-reference", "tools", "src/python", "tests")
_SCOPE_BLOCKS = (ast.If, ast.Try, ast.TryStar, ast.With, ast.For, ast.While)


def _module_scope(statements: Iterable[ast.stmt]) -> Iterator[ast.stmt]:
    """Module-scope statements, including those nested in if/try/with/loop blocks, not in defs."""

    for statement in statements:
        yield statement
        if isinstance(statement, _SCOPE_BLOCKS):
            for field in ("body", "orelse", "finalbody"):
                yield from _module_scope(getattr(statement, field, []))
            for handler in getattr(statement, "handlers", []):
                yield from _module_scope(handler.body)


def _binds_getattr(statement: ast.stmt) -> bool:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return statement.name == "__getattr__"
    if isinstance(statement, (ast.Import, ast.ImportFrom)):
        return any((alias.asname or alias.name) == "__getattr__" for alias in statement.names)
    if isinstance(statement, ast.Assign):
        targets = [node for target in statement.targets for node in ast.walk(target)]
    elif isinstance(statement, (ast.AnnAssign, ast.AugAssign)):
        targets = [statement.target]
    else:
        return False
    return any(isinstance(node, ast.Name) and node.id == "__getattr__" for node in targets)


def package_getattr_findings(source_path: Path) -> list[SourceFinding]:
    """Reject lazy package bindings except the one directly owned facade definition."""

    if source_path.name != "__init__.py":
        return []
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    bindings = [statement for statement in _module_scope(tree.body) if _binds_getattr(statement)]
    # Canonical data_type owns this one closed PEP562 export facade.
    approved = (
        source_path.parts[-5:]
        == ("canonical-reference", "src", "kamerton_canonical", "data_type", "__init__.py")
        and len(bindings) == 1
        and isinstance(bindings[0], ast.FunctionDef)
        and bindings[0] in tree.body
        and not bindings[0].decorator_list
    )
    return [
        SourceFinding(
            source_path,
            statement.lineno,
            PACKAGE_GETATTR_RULE,
            "package initializer binds a module-level __getattr__ (lazy import)",
        )
        for statement in bindings
        if not approved
    ]


def audit_package_getattr(repository_root: Path) -> tuple[SourceFinding, ...]:
    """Scan every package initializer under every Python root the checkers scan."""

    roots = tuple(repository_root / root for root in PACKAGE_GETATTR_ROOTS)
    findings = [
        finding
        for source_path in python_source_paths(roots)
        if source_path.name == "__init__.py"
        for finding in package_getattr_findings(source_path)
    ]
    return tuple(sorted(findings, key=lambda finding: (str(finding.path), finding.line_number)))


def audit_python_roots(roots: Iterable[Path], budgets: SourceBudgets) -> tuple[SourceFinding, ...]:
    findings: list[SourceFinding] = []
    for source_path in python_source_paths(roots):
        findings.extend(audit_python_file(source_path, budgets))
    return tuple(
        sorted(
            findings,
            key=lambda finding: (str(finding.path), finding.line_number, finding.rule_id),
        )
    )


_SOURCE_SUFFIXES = frozenset(
    {".py", ".cs", ".rs", ".jl", ".mojo", ".c", ".h", ".cpp", ".hpp", ".cc", ".cxx", ".hip"}
)
_EVASIVE_FOLDER = re.compile(
    r"(?:part[_-]?[0-9]+|misc(?:ellaneous)?|[a-z](?:-|_to_|_)[a-z])\Z", re.IGNORECASE
)
_FOLDER_LIMIT = 25  # A before/after ratchet, not a stored oversized-folder list.


def _source_git(root: Path, *arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        [
            selected_executable(root, "git"),
            "--no-optional-locks",
            "--no-replace-objects",
            "-C",
            str(root),
            *arguments,
        ],
        capture_output=True,
        check=False,
        timeout=30,
        env={name: value for name, value in os.environ.items() if not name.startswith("GIT_")},
    )


def _handwritten_path(relative: str) -> bool:
    parts = Path(relative).parts
    return bool(
        parts
        and parts[0] in {"src", "tools", "canonical-reference", "tests"}
        and Path(relative).suffix in _SOURCE_SUFFIXES
        and not {"vendor", "third_party", "third-party", "node_modules", "generated"}.intersection(
            parts
        )
    )


def _folder_exception(files: list[Path]) -> bool:
    for path in files:
        lines = path.read_text().splitlines()
        if lines:
            records, invalid = read_source_exceptions(((1, lines[0]),), ())
            if not invalid and any(record.rules == {"SOURCE_FOLDER_SIZE"} for record in records):
                return True
    return False


def _organized_sources(
    root: Path, content: bytes
) -> tuple[dict[Path, list[Path]], list[SourceFinding]]:
    sources: dict[Path, list[Path]] = {}
    findings: list[SourceFinding] = []
    for encoded in sorted(set(content.split(b"\0")) - {b""}):
        relative = encoded.decode()
        path = root / relative
        if not _handwritten_path(relative) or not path.is_file() or path.is_symlink():
            continue
        # Payload/data/protocol names are not source organization; only source suffixes
        # participate. Declared generated source is excluded by the same note in both versions.
        if re.search(_GENERATED_NOTE, path.read_text(), flags=re.IGNORECASE | re.MULTILINE):
            continue
        sources.setdefault(path.parent, []).append(path)
        if any(_EVASIVE_FOLDER.fullmatch(part) for part in Path(relative).parts[:-1]):
            findings.append(
                SourceFinding(
                    path,
                    1,
                    "SOURCE_ORGANIZATION_EVASION",
                    "handwritten source uses a numbered Part, Misc or alphabetical-range folder",
                )
            )
    return sources, findings


_GENERATED_NOTE = r"^[ \t]*(#|//|/\*|\*)[ \t]*(@generated|generated (by|from)|<auto-generated)"


def audit_source_organization(
    root: Path,
    comparison_ref: str | None = None,
) -> tuple[SourceFinding, ...]:
    """Compare before/after folder counts and reject recognizable responsibility splits."""
    status = _source_git(root, "status", "--porcelain", "--untracked-files=normal")
    if comparison_ref is None and status.stdout:
        reference = "HEAD"  # Explicitly local dirty-worktree comparison, not branch acceptance.
    else:
        comparison_ref = require_comparison_ref(comparison_ref)
        base = _source_git(root, "merge-base", "HEAD", comparison_ref)
        if base.returncode:
            raise ValueError(
                "Cannot resolve actual comparison merge-base. Why: missing history cannot "
                "establish the complete change scope. Fix: fetch the genuine branch/base "
                "history; never substitute a guessed baseline. This scope is non-waivable."
            )
        reference = base.stdout.decode("ascii").strip()
    before = _source_git(root, "ls-tree", "-r", "-z", "--name-only", reference)
    current = _source_git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    generated = _source_git(
        root,
        "grep",
        "-l",
        "-z",
        "-I",
        "-i",
        "-E",
        _GENERATED_NOTE,
        reference,
        "--",
        "src",
        "tools",
        "canonical-reference",
        "tests",
    )
    if (
        status.returncode
        or before.returncode
        or current.returncode
        or generated.returncode not in (0, 1)
    ):
        raise ValueError(
            "Cannot establish before/after source folder counts. Why: the 25-file rule "
            "must compare actual versions, not a stored exception census. Fetch the genuine "
            "parent commit; do not substitute a guessed baseline. This comparison is non-waivable."
        )
    generated_paths = {
        path.decode().split(":", 1)[1] for path in generated.stdout.split(b"\0") if path
    }
    previous = Counter(
        str(Path(path.decode()).parent)
        for path in before.stdout.split(b"\0")
        if path and _handwritten_path(path.decode()) and path.decode() not in generated_paths
    )
    sources, findings = _organized_sources(root, current.stdout)
    for folder, files in sorted(sources.items()):
        old = previous[str(folder.relative_to(root))]
        if len(files) > _FOLDER_LIMIT and len(files) > old and not _folder_exception(files):
            findings.append(
                SourceFinding(
                    files[0],
                    1,
                    "SOURCE_FOLDER_SIZE",
                    f"folder grows from {old} to {len(files)} source/test files; "
                    f"limit is {_FOLDER_LIMIT}",
                )
            )
    return tuple(findings)


__all__ = [
    "PACKAGE_GETATTR_ROOTS",
    "PACKAGE_GETATTR_RULE",
    "SourceFinding",
    "audit_package_getattr",
    "audit_python_file",
    "audit_python_roots",
    "package_getattr_findings",
    "python_source_paths",
]


def main() -> None:
    """Expose the quick source-organization guard without native SDK or numerical claims."""
    parser = argparse.ArgumentParser(
        description="Check source organization against its actual Git predecessor."
    )
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument("--comparison-ref", required=True)
    arguments = parser.parse_args()
    root = arguments.repository_root.resolve(strict=True)
    findings = audit_source_organization(root, arguments.comparison_ref)
    for finding in findings:
        print(finding.render(root))
    raise SystemExit(1 if findings else 0)


if __name__ == "__main__":
    main()
