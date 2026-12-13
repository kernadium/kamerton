"""Runtime Node executable resolution and fail-closed JavaScript/MJS lint for the docs site."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from kamerton_build import shared_tools
from kamerton_smoke.process import StagedExecutableError, staged_executable

from .bundle import bundle
from .node_tools import DocumentationToolError
from .scripts import module_sources

_FORBIDDEN_ASSET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdebugger\b"), "debugger statement"),
    (re.compile(r"\beval\s*\("), "eval() call"),
    (re.compile(r"\bnew\s+Function\s*\("), "new Function() call"),
    (re.compile(r"\bconsole\.log\s*\("), "console.log() call"),
)
_SCRIPT_SUFFIXES = frozenset({".js", ".mjs"})
_SCRIPT_DIRS = (
    "tools/docs-site/assets",
    "tools/docs-site/build-tools",
    "tools/quality/tests/docs_site",
)
_JS_STRING_OR_COMMENT = re.compile(
    r'"(?:\\.|[^"\\\n])*"'
    r"|'(?:\\.|[^'\\\n])*'"
    r"|`(?:\\.|[^`\\])*`"
    r"|//[^\n]*"
    r"|/\*[\s\S]*?\*/"
)


def node_executable(root: Path | None = None) -> str:
    """Resolve Node from PATH, or from the staged test-tools locator when PATH is closed."""
    node = shutil.which("node")
    if node is not None:
        return node
    target = shared_tools.CHECKOUT_ROOT if root is None else root
    try:
        return str(staged_executable(target, "node"))
    except StagedExecutableError as error:
        raise DocumentationToolError(
            f"node is not on PATH and staged node lookup failed: {error}"
        ) from error


def docs_script_paths(root: Path) -> tuple[Path, ...]:
    """Every JavaScript and ES-module file owned by the documentation site and its JS tests."""
    paths: list[Path] = []
    for relative in _SCRIPT_DIRS:
        folder = root / relative
        if not folder.is_dir():
            continue
        for candidate in sorted(folder.rglob("*")):
            if candidate.suffix not in _SCRIPT_SUFFIXES:
                continue
            if candidate.is_symlink() or not candidate.is_file():
                raise ValueError(f"documentation script is not a regular file: {candidate}")
            paths.append(candidate)
    return tuple(paths)


def _strip_js_comments(text: str) -> str:
    def replace(match: re.Match[str]) -> str:
        token = match.group(0)
        if token.startswith("//"):
            return ""
        if token.startswith("/*"):
            return "\n" * token.count("\n")
        return token

    return _JS_STRING_OR_COMMENT.sub(replace, text)


def _check_asset_rules(root: Path, script: Path) -> list[str]:
    findings: list[str] = []
    cleaned = _strip_js_comments(script.read_text(encoding="utf-8"))
    relative = script.relative_to(root).as_posix()
    for line_no, line in enumerate(cleaned.splitlines(), start=1):
        for pattern, label in _FORBIDDEN_ASSET_PATTERNS:
            if pattern.search(line):
                findings.append(f"{relative}:{line_no}: forbidden {label}")
    return findings


def _check_node_syntax(node: str, root: Path, script: Path) -> str | None:
    completed = subprocess.run(
        (node, "--check", str(script)),
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    if completed.returncode == 0:
        return None
    detail = (completed.stderr or completed.stdout).strip().splitlines()
    summary = detail[0] if detail else f"exit code {completed.returncode}"
    return f"{script.relative_to(root).as_posix()}: node --check failed: {summary}"


def lint_scripts(root: Path) -> tuple[Path, ...]:
    """Syntax-check, lint, and bundle-verify every docs-site JS/MJS file; fail closed."""
    scripts = docs_script_paths(root)
    if not scripts:
        raise ValueError("no documentation scripts found to lint")
    node = node_executable(root)
    assets_root = (root / "tools/docs-site/assets").resolve()
    findings: list[str] = []
    for script in scripts:
        syntax_error = _check_node_syntax(node, root, script)
        if syntax_error is not None:
            findings.append(syntax_error)
        if script.resolve().is_relative_to(assets_root):
            findings.extend(_check_asset_rules(root, script))
    sources = module_sources(root / "tools/docs-site")
    if sources:
        entries = sorted(
            name
            for name in sources
            if name in {"site.mjs", "labs/index.mjs"} or name.startswith("figures/")
        )
        if entries:
            bundle(sources, entries, "")
    if findings:
        details = "\n".join(f"- {item}" for item in findings)
        raise ValueError(
            f"documentation script lint failed with {len(findings)} finding(s):\n{details}"
        )
    return scripts
