"""Deterministic static AST import closure for canonical numerical producer modules."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from pathlib import Path

from .errors import ConfigurationError

_PACKAGE_NAME = "kamerton_canonical"
_PACKAGE_PREFIX = f"{_PACKAGE_NAME}."


def _regular_file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise ConfigurationError(f"source closure path must be a regular file: {path}")
    return path.resolve(strict=True)


def _resolve_module(package_root: Path, module_name: str) -> Path | None:
    if module_name == _PACKAGE_NAME:
        init_path = package_root / "__init__.py"
        return _regular_file(init_path) if init_path.exists() else None
    if not module_name.startswith(_PACKAGE_PREFIX):
        return None
    parts = module_name[len(_PACKAGE_PREFIX) :].split(".")
    file_path = package_root.joinpath(*parts).with_suffix(".py")
    if file_path.exists():
        return _regular_file(file_path)
    init_path = package_root.joinpath(*parts, "__init__.py")
    return _regular_file(init_path) if init_path.exists() else None


def _ancestor_inits(package_root: Path, file_path: Path) -> list[Path]:
    relative = file_path.relative_to(package_root)
    result: list[Path] = []
    top_init = package_root / "__init__.py"
    if top_init.exists():
        result.append(_regular_file(top_init))
    for depth in range(len(relative.parts) - 1):
        init_path = package_root.joinpath(*relative.parts[: depth + 1], "__init__.py")
        if init_path.exists():
            result.append(_regular_file(init_path))
    return result


def _relative_module_name(
    package_parts: tuple[str, ...], level: int, module: str | None, relative_path: str
) -> str:
    if level - 1 > len(package_parts):
        raise ConfigurationError(f"invalid relative import in {relative_path}")
    base = package_parts[: len(package_parts) - (level - 1)]
    return ".".join((*base, module)) if module else ".".join(base)


def _node_imported_names(
    node: ast.AST, package_parts: tuple[str, ...] | None, source_label: str
) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    if node.level > 0:
        if package_parts is None:
            return []
        module = _relative_module_name(package_parts, node.level, node.module, source_label)
    else:
        module = node.module or ""
    if not module:
        return []
    return [module, *(f"{module}.{alias.name}" for alias in node.names)]


def _file_imported_names(
    file_path: Path, package_parts: tuple[str, ...] | None, source_label: str
) -> list[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=source_label)
    names: list[str] = []
    for node in ast.walk(tree):
        names.extend(_node_imported_names(node, package_parts, source_label))
    return names


def imported_canonical_modules(package_root: Path, source_paths: Sequence[Path]) -> tuple[str, ...]:
    """Return every kamerton_canonical module name statically imported by source_paths."""
    if not source_paths:
        raise ConfigurationError("imported canonical modules require at least one source file")
    root = package_root.resolve(strict=True)
    discovered: set[str] = set()
    for raw_path in source_paths:
        resolved = _regular_file(raw_path)
        for name in _file_imported_names(resolved, None, str(resolved)):
            if _resolve_module(root, name) is not None:
                discovered.add(name)
    if not discovered:
        raise ConfigurationError("source files import no kamerton_canonical modules")
    return tuple(sorted(discovered))


def canonical_source_closure(package_root: Path, entry_modules: Sequence[str]) -> tuple[Path, ...]:
    """Return every kamerton_canonical .py file statically reachable from entry_modules."""
    if not entry_modules:
        raise ConfigurationError("source closure requires at least one entry module")
    root = package_root.resolve(strict=True)
    if not root.is_dir():
        raise ConfigurationError(f"source closure package root is not a directory: {package_root}")
    pending: list[Path] = []
    for entry in entry_modules:
        resolved = _resolve_module(root, entry)
        if resolved is None:
            raise ConfigurationError(f"source closure entry module not found: {entry}")
        pending.append(resolved)
    visited: set[Path] = set()
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        pending.extend(init for init in _ancestor_inits(root, current) if init not in visited)
        relative = current.relative_to(root)
        package_parts = (_PACKAGE_NAME, *relative.parts[:-1])
        for name in _file_imported_names(current, package_parts, relative.as_posix()):
            target = _resolve_module(root, name)
            if target is not None and target not in visited:
                pending.append(target)
    return tuple(sorted(visited))


__all__ = [
    "canonical_source_closure",
    "imported_canonical_modules",
]
