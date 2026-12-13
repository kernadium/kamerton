"""Python import graph of one recorded unit, classified for the ARCH-001 edge matrix.

Every statically resolvable dependency form is recorded: ``import``/``from`` statements anywhere in
a module (including function bodies and ``TYPE_CHECKING`` blocks), attribute chains below an
imported package, and ``importlib.import_module``/``__import__``/``find_spec`` calls with literal
names. A dynamic import whose target is not a literal cannot be classified and fails closed.
"""

from __future__ import annotations

import ast
import importlib.util
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from .architecture_edges_model import (
    KIND_ENGINE,
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    ROLE_COMPOSITION_ROOT,
    DependencyTarget,
    SourceEdge,
)

_STANDARD_LIBRARY = frozenset(sys.stdlib_module_names) | {"__future__"}
_DYNAMIC_CALLS = frozenset(
    {"__import__", "builtins.__import__", "importlib.import_module", "importlib.util.find_spec"}
)
_DYNAMIC_TARGET = "<nonliteral dynamic import>"


@dataclass(frozen=True, slots=True)
class PythonUnitSpec:
    """One recorded Python package whose files and imports are audited."""

    package_name: str
    package_root: Path
    role_paths: tuple[tuple[Path, str], ...]
    package_roots: Mapping[str, Path]
    shared_names: frozenset[str]
    engine_names: frozenset[str]
    local_names: frozenset[str]
    external_imports_permitted: bool = True
    external_import_names: frozenset[str] = frozenset()
    external_import_names_by_role: Mapping[str, frozenset[str]] = field(default_factory=dict)
    shared_symbols: Mapping[str, frozenset[str]] = field(default_factory=dict)
    shared_import_owners: Mapping[str, Path | frozenset[Path]] = field(default_factory=dict)
    public_shared_packages: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class PythonFileRole:
    path: Path
    module: str
    role: str | None


def _module_name(spec: PythonUnitSpec, path: Path) -> str:
    parts = path.relative_to(spec.package_root).with_suffix("").parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join((spec.package_name, *parts))


def role_for_path(spec: PythonUnitSpec, path: Path) -> str | None:
    """Return the role of the longest recorded path that is the file itself or one of its parents.

    A recorded file designates that file only; a recorded directory designates everything below it.
    """

    if path == spec.package_root / "__init__.py":
        return ROLE_COMPOSITION_ROOT
    ordered = sorted(spec.role_paths, key=lambda row: len(row[0].parts), reverse=True)
    return next(
        (role for recorded, role in ordered if path == recorded or recorded in path.parents),
        None,
    )


def python_file_roles(spec: PythonUnitSpec) -> tuple[PythonFileRole, ...]:
    """Classify every production module by the longest recorded path that contains it."""

    rows: list[PythonFileRole] = []
    for path in sorted(spec.package_root.rglob("*.py")):
        if "__pycache__" in path.parts or path.is_symlink():
            continue
        rows.append(PythonFileRole(path, _module_name(spec, path), role_for_path(spec, path)))
    return tuple(rows)


def _module_file(roots: Mapping[str, Path], dotted: str) -> Path | None:
    """Return the file (or namespace directory) that defines one dotted module, if any."""

    top, _separator, rest = dotted.partition(".")
    root = roots.get(top)
    if root is None:
        return None
    base = root.joinpath(*rest.split(".")) if rest else root
    for candidate in (base.with_suffix(".py"), base / "__init__.py"):
        if candidate.is_file():
            return candidate
    return base if not rest and base.is_dir() else None


def _module_exists(roots: Mapping[str, Path], dotted: str) -> bool:
    return _module_file(roots, dotted) is not None


def _resolved_module(roots: Mapping[str, Path], dotted: str) -> str:
    """Return the longest prefix of a dotted reference that names a module in a known root."""

    parts = dotted.split(".")
    if parts[0] not in roots:
        return dotted
    for length in range(len(parts), 0, -1):
        candidate = ".".join(parts[:length])
        if _module_exists(roots, candidate):
            return candidate
    return parts[0]


def classify_python_target(spec: PythonUnitSpec, module: str) -> DependencyTarget:
    """Classify one resolved dotted module against the unit's recorded roles and packages."""

    top = module.partition(".")[0]
    if top == spec.package_name:
        return _package_target(spec, module)
    if top in spec.shared_names:
        return _shared_target(spec, module, top)
    if top in spec.engine_names:
        return DependencyTarget(KIND_ENGINE, module)
    if top in _STANDARD_LIBRARY:
        return DependencyTarget(KIND_STANDARD_LIBRARY, top)
    if (
        top in spec.local_names
        or top == _DYNAMIC_TARGET
        or (not spec.external_imports_permitted and top not in spec.external_import_names)
    ):
        return DependencyTarget(KIND_UNCLASSIFIED, module)
    return DependencyTarget(KIND_EXTERNAL, top)


def _shared_target(spec: PythonUnitSpec, module: str, top: str) -> DependencyTarget:
    resolved = _resolved_module(spec.package_roots, module)
    suffix = module.removeprefix(resolved).removeprefix(".")
    head = suffix.partition(".")[0]
    if top in spec.public_shared_packages:
        exceptions = spec.shared_symbols.get(resolved, frozenset())
        if head and (
            head == "*" or (head.startswith("_") and head != "__all__" and head not in exceptions)
        ):
            return DependencyTarget(KIND_UNCLASSIFIED, module)
        return DependencyTarget(KIND_SHARED, resolved, top)
    symbols = spec.shared_symbols.get(resolved)
    if symbols is not None and suffix and head not in symbols:
        return DependencyTarget(KIND_UNCLASSIFIED, module)
    return DependencyTarget(KIND_SHARED, resolved, top)


def _package_target(spec: PythonUnitSpec, module: str) -> DependencyTarget:
    path = _module_file(spec.package_roots, module)
    if module == spec.package_name or path is None:
        return DependencyTarget(KIND_ROLE, module, ROLE_COMPOSITION_ROOT)
    role = role_for_path(spec, path)
    if role is None:
        return DependencyTarget(KIND_UNCLASSIFIED, module)
    return DependencyTarget(KIND_ROLE, module, role)


def _relative_base(module: str, is_package: bool, level: int, name: str | None) -> str:
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    retained = package_parts[: len(package_parts) - (level - 1)]
    return ".".join((*retained, *([name] if name else [])))


def _literal(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _dotted(node: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return (node.id, *reversed(parts))


class _ImportCollector:
    def __init__(self, spec: PythonUnitSpec, file_role: PythonFileRole) -> None:
        self.spec = spec
        self.module = file_role.module
        self.is_package = file_role.path.name == "__init__.py"
        self.bindings: dict[str, str] = {}
        self.targets: list[tuple[int, str]] = []

    def _tracks_symbols(self, module: str) -> bool:
        return (
            module in self.spec.shared_symbols
            or module.partition(".")[0] in self.spec.public_shared_packages
        )

    def _add(self, line: int, dotted: str) -> str:
        resolved = _resolved_module(self.spec.package_roots, dotted)
        target = dotted if self._tracks_symbols(resolved) else resolved
        self.targets.append((line, target))
        return resolved

    def visit_import(self, node: ast.Import) -> None:
        for alias in node.names:
            resolved = self._add(node.lineno, alias.name)
            if alias.asname:
                self.bindings[alias.asname] = resolved
            else:
                top = alias.name.partition(".")[0]
                self.bindings[top] = top

    def visit_import_from(self, node: ast.ImportFrom) -> None:
        base = (
            _relative_base(self.module, self.is_package, node.level, node.module)
            if node.level
            else node.module or ""
        )
        for alias in node.names:
            candidate = (
                f"{base}.*"
                if alias.name == "*" and self._tracks_symbols(base)
                else base
                if alias.name == "*"
                else f"{base}.{alias.name}"
            )
            resolved = self._add(node.lineno, candidate)
            if alias.name != "*" and resolved == candidate:
                self.bindings[alias.asname or alias.name] = resolved

    def visit_call(self, node: ast.Call) -> None:
        callee = _dotted(node.func)
        if callee is None or not node.args:
            return
        name = ".".join((self.bindings.get(callee[0], callee[0]), *callee[1:]))
        if name not in _DYNAMIC_CALLS:
            return
        target = _literal(node.args[0])
        if target is None:
            self.targets.append((node.lineno, _DYNAMIC_TARGET))
        elif target.startswith("."):
            package = _literal(node.args[1]) if len(node.args) > 1 else None
            resolved = importlib.util.resolve_name(target, package) if package else _DYNAMIC_TARGET
            self._add(node.lineno, resolved)
        else:
            self._add(node.lineno, target)

    def visit_attribute(self, node: ast.Attribute) -> None:
        chain = _dotted(node)
        if chain is None or chain[0] not in self.bindings:
            return
        bound = self.bindings[chain[0]]
        if bound.partition(".")[0] not in self.spec.package_roots:
            return
        full = ".".join((bound, *chain[1:]))
        resolved = _resolved_module(self.spec.package_roots, full)
        if self._tracks_symbols(resolved):
            self.targets.append((node.lineno, full))
        elif resolved != bound and resolved.startswith(f"{bound}."):
            self.targets.append((node.lineno, resolved))


def _collect(collector: _ImportCollector, tree: ast.AST) -> None:
    nodes = tuple(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.Import):
            collector.visit_import(node)
        elif isinstance(node, ast.ImportFrom):
            collector.visit_import_from(node)
    for node in nodes:
        if isinstance(node, ast.Call):
            collector.visit_call(node)
        elif isinstance(node, ast.Attribute):
            collector.visit_attribute(node)


def python_file_edges(
    spec: PythonUnitSpec, file_role: PythonFileRole, repository_root: Path
) -> Iterator[SourceEdge]:
    """Yield every classified dependency edge of one production module."""

    if file_role.role is None:
        return
    tree = ast.parse(file_role.path.read_text(encoding="utf-8"), filename=str(file_role.path))
    collector = _ImportCollector(spec, file_role)
    _collect(collector, tree)
    relative = file_role.path.relative_to(repository_root).as_posix()
    selected = replace(
        spec,
        external_import_names=spec.external_import_names_by_role.get(
            file_role.role, spec.external_import_names
        ),
    )
    for line, module in sorted(set(collector.targets)):
        target = classify_python_target(selected, module)
        # Exact selected symbols/leaf modules own their imports independently of
        # a containing namespace's separate import owners. RNG declarations
        # retain their single authenticated owner.
        owner_prefix = max(
            (
                prefix
                for prefix in selected.shared_import_owners
                if module == prefix or module.startswith(f"{prefix}.")
            ),
            key=len,
            default=None,
        )
        if owner_prefix is not None:
            owner = selected.shared_import_owners[owner_prefix]
            allowed_owners = owner if isinstance(owner, frozenset) else (owner,)
            if not any(
                file_role.path == entry or entry in file_role.path.parents
                for entry in allowed_owners
            ):
                target = DependencyTarget(KIND_UNCLASSIFIED, module)
        yield SourceEdge(relative, line, file_role.role, target)


__all__ = [
    "PythonFileRole",
    "PythonUnitSpec",
    "classify_python_target",
    "python_file_edges",
    "python_file_roles",
    "role_for_path",
]
