"""Semantic Python dependency inspection shared by architecture boundary tests."""

import ast
import importlib.util
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

_GETATTR_MINIMUM_ARGUMENT_COUNT = 2


@dataclass(frozen=True, slots=True)
class DependencyInspection:
    """Carry resolved module targets and unsafe dynamic-import source lines."""

    modules: frozenset[str]
    nonliteral_dynamic_import_lines: tuple[int, ...]
    forbidden_primitive_lines: tuple[int, ...]


@dataclass(slots=True)
class _InspectionState:
    bindings: dict[str, str]
    dependencies: set[str]
    top_package: str
    dynamic_lines: set[int] = field(default_factory=set)
    forbidden_lines: set[int] = field(default_factory=set)


def module_name_for_path(module_path: Path, *, package_root: Path, package_name: str) -> str:
    """Return the importable module name for one source file below a package root."""

    relative = module_path.relative_to(package_root).with_suffix("")
    parts = relative.parts
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join((package_name, *parts))


def inspect_package_closure(
    module_paths: Iterable[Path], *, package_root: Path, package_name: str
) -> frozenset[str]:
    """Follow the existing inspector's resolved imports, including package initializers."""

    sources = {
        module_name_for_path(path, package_root=package_root, package_name=package_name): path
        for path in package_root.rglob("*.py")
    }
    pending = [
        module_name_for_path(path, package_root=package_root, package_name=package_name)
        for path in module_paths
    ]
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        visited.add(name)
        inspection = inspect_module_dependencies(sources[name], name)
        assert not inspection.nonliteral_dynamic_import_lines, f"unresolved imports in {name}"
        targets = set(inspection.modules)
        targets.update(name.rsplit(".", count)[0] for count in range(1, name.count(".") + 1))
        for dependency in targets:
            target = dependency
            while target.startswith(package_name) and target not in sources:
                target = target.rpartition(".")[0]
            if target in sources and target not in visited:
                pending.append(target)
    return frozenset(visited)


def _package_name(module_name: str, module_path: Path) -> str:
    return module_name if module_path.name == "__init__.py" else module_name.rpartition(".")[0]


def _relative_module(*, package_name: str, level: int, imported_module: str | None) -> str:
    package_parts = package_name.split(".")
    retained_count = len(package_parts) - (level - 1)
    if retained_count < 0:
        return ""
    suffix = () if imported_module is None else tuple(imported_module.split("."))
    return ".".join((*package_parts[:retained_count], *suffix))


def _attribute_parts(node: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    return (current.id, *reversed(parts))


def _resolved_expression(node: ast.expr, bindings: dict[str, str]) -> str | None:
    parts = _attribute_parts(node)
    if parts is None:
        return None
    root = bindings.get(parts[0], parts[0])
    return ".".join((root, *parts[1:]))


def _literal_string(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _dynamic_callable_name(node: ast.expr, bindings: dict[str, str]) -> str | None:
    direct = _resolved_expression(node, bindings)
    if direct is not None:
        return direct
    if not isinstance(node, ast.Call) or len(node.args) < _GETATTR_MINIMUM_ARGUMENT_COUNT:
        return None
    if _resolved_expression(node.func, bindings) != "getattr":
        return None
    owner = _resolved_expression(node.args[0], bindings)
    attribute = _literal_string(node.args[1])
    if owner in {"builtins", "__builtins__"} and attribute == "__import__":
        return f"{owner}.{attribute}"
    if owner == "importlib" and attribute == "import_module":
        return f"{owner}.{attribute}"
    return None


def _dynamic_target(call: ast.Call, bindings: dict[str, str]) -> tuple[str, ast.expr] | None:
    callable_name = _dynamic_callable_name(call.func, bindings)
    if (
        callable_name
        not in {
            "__import__",
            "__builtins__.__import__",
            "builtins.__import__",
            "importlib.import_module",
        }
        or not call.args
    ):
        return None
    return callable_name, call.args[0]


def _assignment_bindings(syntax_tree: ast.AST, bindings: dict[str, str]) -> None:
    assignments = tuple(node for node in ast.walk(syntax_tree) if isinstance(node, ast.Assign))
    for _pass_number in range(len(assignments) + 1):
        changed = False
        for assignment in assignments:
            if len(assignment.targets) != 1 or not isinstance(assignment.targets[0], ast.Name):
                continue
            resolved = _resolved_expression(assignment.value, bindings)
            if resolved is not None and bindings.get(assignment.targets[0].id) != resolved:
                bindings[assignment.targets[0].id] = resolved
                changed = True
        if not changed:
            return


def _record_import(node: ast.Import, dependencies: set[str], bindings: dict[str, str]) -> None:
    for alias in node.names:
        dependencies.add(alias.name)
        local_name = alias.asname or alias.name.partition(".")[0]
        bindings[local_name] = alias.name if alias.asname else local_name


def _record_from_import(
    node: ast.ImportFrom,
    package_name: str,
    dependencies: set[str],
    bindings: dict[str, str],
) -> None:
    base = (
        _relative_module(
            package_name=package_name,
            level=node.level,
            imported_module=node.module,
        )
        if node.level > 0
        else node.module or ""
    )
    if base and not (node.level > 0 and node.module is None):
        dependencies.add(base)
    for alias in node.names:
        if alias.name == "*":
            continue
        target = ".".join(part for part in (base, alias.name) if part)
        dependencies.add(target)
        bindings[alias.asname or alias.name] = target


def _collect_imports(syntax_tree: ast.AST, package_name: str) -> tuple[dict[str, str], set[str]]:
    bindings: dict[str, str] = {}
    dependencies: set[str] = set()
    for node in ast.walk(syntax_tree):
        if isinstance(node, ast.Import):
            _record_import(node, dependencies, bindings)
        elif isinstance(node, ast.ImportFrom):
            _record_from_import(node, package_name, dependencies, bindings)
    return bindings, dependencies


def _record_dynamic_import(
    call: ast.Call,
    state: _InspectionState,
) -> bool:
    dynamic = _dynamic_target(call, state.bindings)
    if dynamic is None:
        return False
    _callable_name, target_node = dynamic
    state.forbidden_lines.add(call.lineno)
    target = _literal_string(target_node)
    if target is None:
        state.dynamic_lines.add(call.lineno)
    elif not target.startswith("."):
        state.dependencies.add(target)
    else:
        package_argument = call.args[1] if len(call.args) > 1 else None
        package = _literal_string(package_argument)
        if package is None:
            state.dynamic_lines.add(call.lineno)
        else:
            state.dependencies.add(importlib.util.resolve_name(target, package))
    return True


def _record_getattr(
    call: ast.Call,
    state: _InspectionState,
) -> None:
    if len(call.args) < _GETATTR_MINIMUM_ARGUMENT_COUNT:
        return
    owner = _resolved_expression(call.args[0], state.bindings)
    attribute = _literal_string(call.args[1])
    if owner is not None and attribute is not None:
        state.dependencies.add(f"{owner}.{attribute}")
    elif owner is not None and (
        owner == state.top_package or owner.startswith(f"{state.top_package}.")
    ):
        state.dynamic_lines.add(call.lineno)
    if owner in {"builtins", "__builtins__", "importlib"}:
        state.forbidden_lines.add(call.lineno)


def _dynamic_attribute_target(node: ast.Attribute, bindings: dict[str, str]) -> str | None:
    parts: list[str] = []
    current: ast.expr = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Call):
        return None
    dynamic = _dynamic_target(current, bindings)
    if dynamic is None:
        return None
    _callable_name, target_node = dynamic
    target = _literal_string(target_node)
    if target is None or target.startswith("."):
        return None
    return ".".join((target, *reversed(parts)))


def _record_subscript(node: ast.Subscript, state: _InspectionState) -> None:
    owner = _resolved_expression(node.value, state.bindings)
    if owner != "sys.modules":
        return
    state.forbidden_lines.add(node.lineno)
    target = _literal_string(node.slice)
    if target is None:
        state.dynamic_lines.add(node.lineno)
    else:
        state.dependencies.add(target)


def _record_call(
    call: ast.Call,
    state: _InspectionState,
) -> None:
    if _record_dynamic_import(call, state):
        return
    callable_name = _resolved_expression(call.func, state.bindings)
    if callable_name in {"eval", "exec", "builtins.eval", "builtins.exec"}:
        state.forbidden_lines.add(call.lineno)
    if callable_name == "getattr":
        _record_getattr(call, state)


def _collect_expressions(
    syntax_tree: ast.AST,
    state: _InspectionState,
) -> None:
    for node in ast.walk(syntax_tree):
        if isinstance(node, ast.Attribute):
            resolved = _resolved_expression(node, state.bindings)
            if resolved is None:
                resolved = _dynamic_attribute_target(node, state.bindings)
            if resolved is not None:
                state.dependencies.add(resolved)
                if resolved == "sys.modules" or resolved.startswith("sys.modules."):
                    state.forbidden_lines.add(node.lineno)
        elif isinstance(node, ast.Call):
            _record_call(node, state)
        elif isinstance(node, ast.Subscript):
            _record_subscript(node, state)


def inspect_module_dependencies(module_path: Path, module_name: str) -> DependencyInspection:
    """Resolve imports, package attributes, and runtime import primitives without execution."""

    syntax_tree = ast.parse(module_path.read_text(encoding="utf-8"), filename=str(module_path))
    bindings, dependencies = _collect_imports(syntax_tree, _package_name(module_name, module_path))
    _assignment_bindings(syntax_tree, bindings)
    state = _InspectionState(
        bindings,
        dependencies,
        module_name.partition(".")[0],
    )
    _collect_expressions(syntax_tree, state)
    return DependencyInspection(
        frozenset(state.dependencies),
        tuple(sorted(state.dynamic_lines)),
        tuple(sorted(state.forbidden_lines)),
    )


def package_concerns(
    inspection: DependencyInspection, package_name: str = "kamerton_canonical"
) -> frozenset[str]:
    """Project resolved package dependencies onto their first concern component."""

    prefix = f"{package_name}."
    return frozenset(
        dependency.removeprefix(prefix).partition(".")[0]
        for dependency in inspection.modules
        if dependency.startswith(prefix)
    )


def depends_on(inspection: DependencyInspection, module_name: str) -> bool:
    """Return whether a resolved target is the named module or one of its attributes."""

    return any(
        dependency == module_name or dependency.startswith(f"{module_name}.")
        for dependency in inspection.modules
    )
