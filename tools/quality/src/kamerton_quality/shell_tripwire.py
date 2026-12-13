"""Reject unreviewed action identities and Python shell execution, not recipe wording."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

from kamerton_build.generate import products
from kamerton_build.registry import Registry

from .dependencies.dependency_inventory import CI_ACTIONS, workflow_files
from .registry_values import SourceFinding

# The pinned identity of one action; a trailing comment (such as "# v5.0.1") is not part of it.
_USES = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)")
_ACTIONS = tuple(f"{name}@{sha}" for name, sha in CI_ACTIONS)


@dataclass(frozen=True, slots=True)
class ShellFinding:
    path: Path
    line_number: int
    rule_id: str

    def render(self, repository_root: Path) -> str:
        return SourceFinding(
            self.path, self.line_number, self.rule_id, "shell execution is not admitted"
        ).render(repository_root)


class _ShellVisitor(ast.NodeVisitor):
    def __init__(self, source_path: Path) -> None:
        self.source_path = source_path
        self.findings: list[ShellFinding] = []
        self.forbidden_names: set[str] = set()

    def visit_Import(self, syntax_node: ast.Import) -> None:
        for alias in syntax_node.names:
            if alias.name == "os":
                self.forbidden_names.add(f"{alias.asname or alias.name}.system")
                self.forbidden_names.add(f"{alias.asname or alias.name}.popen")

    def visit_ImportFrom(self, syntax_node: ast.ImportFrom) -> None:
        if syntax_node.module == "os":
            for alias in syntax_node.names:
                if alias.name in {"system", "popen"}:
                    self.forbidden_names.add(alias.asname or alias.name)

    def visit_Call(self, syntax_node: ast.Call) -> None:
        call_name = _call_name(syntax_node.func)
        shell_keyword = next(
            (keyword for keyword in syntax_node.keywords if keyword.arg == "shell"), None
        )
        shell_forbidden = shell_keyword is not None and not (
            isinstance(shell_keyword.value, ast.Constant) and shell_keyword.value.value is False
        )
        if call_name in self.forbidden_names or shell_forbidden:
            self.findings.append(
                ShellFinding(self.source_path, syntax_node.lineno, "SHELL_PYTHON_FORBIDDEN")
            )
        self.generic_visit(syntax_node)


def _call_name(syntax_node: ast.expr) -> str:
    if isinstance(syntax_node, ast.Name):
        return syntax_node.id
    if isinstance(syntax_node, ast.Attribute):
        prefix = _call_name(syntax_node.value)
        return f"{prefix}.{syntax_node.attr}" if prefix else syntax_node.attr
    return ""


def _workflow_findings(paths: tuple[Path, ...]) -> list[ShellFinding]:
    """Across all workflow files, the used actions must be exactly the reviewed list: the
    first unlisted action is reported where it is used, an unused listed one at the first file."""
    actions = [
        (path, line_number, match.group(1))
        for path in paths
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if (match := _USES.match(line)) is not None
    ]
    if {action for _path, _line, action in actions} == set(_ACTIONS):
        return []
    path, line_number = next(
        ((path, line) for path, line, action in actions if action not in _ACTIONS),
        (paths[0], 1),
    )
    return [ShellFinding(path, line_number, "SHELL_WORKFLOW_ACTION")]


def _executable_findings(repository_root: Path) -> list[ShellFinding]:
    findings: list[ShellFinding] = []
    excluded = {".git", ".venv", "build"}
    for path in repository_root.rglob("*"):
        relative = path.relative_to(repository_root)
        if relative.parts and relative.parts[0] in excluded:
            continue
        if relative.as_posix() == "kamerton" and _generated_frontdoor(repository_root, path):
            continue
        if (
            path.is_symlink()
            or (path.is_file() and path.stat().st_mode & 0o111)
            or (path.is_file() and path.suffix == ".sh")
        ):
            findings.append(ShellFinding(path, 1, "SHELL_EXECUTABLE_SOURCE"))
    return findings


def _generated_frontdoor(root: Path, path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    try:
        return path.read_text() == products(Registry.load(root))["kamerton"]
    except OSError, ValueError, KeyError, TypeError:
        return False


def audit_shell_execution(
    repository_root: Path, source_paths: tuple[Path, ...]
) -> tuple[ShellFinding, ...]:
    findings = _executable_findings(repository_root)
    workflows = workflow_files(repository_root)
    if workflows:
        findings.extend(_workflow_findings(workflows))
    for source_path in source_paths:
        try:
            tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
        except SyntaxError:
            continue
        visitor = _ShellVisitor(source_path)
        visitor.visit(tree)
        findings.extend(visitor.findings)
    return tuple(sorted(findings, key=lambda item: (str(item.path), item.line_number)))


__all__ = ["ShellFinding", "audit_shell_execution"]
