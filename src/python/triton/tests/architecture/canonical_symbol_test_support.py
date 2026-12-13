"""Read the actual closed reference permissions; never duplicate their symbol lists."""

import ast
import importlib.util
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final, cast

CANONICAL: Final = "kamerton_canonical"
_FAMILY_PACKAGE: Final = "kamerton_python_shared"
_TRITON_PACKAGE: Final = "kamerton_triton"
_ROOT = Path(__file__).resolve().parents[5]
_TRITON_ROOT = _ROOT / "src/python/triton/src" / _TRITON_PACKAGE
_FAMILY_ROOT = _ROOT / "src/python/shared/src" / _FAMILY_PACKAGE
_LAYOUT = json.loads((_ROOT / "spec/python-package-layout.json").read_bytes())
_PYTHON = _LAYOUT["shared_python_designation"]
_FAMILY = _LAYOUT["shared_numeric_family_designation"]


def _symbols(rows: list[dict[str, object]]) -> dict[str, frozenset[str]]:
    """Reject malformed or repeated permissions before building the test projection."""
    result: dict[str, frozenset[str]] = {}
    for row in rows:
        module, symbols = row["module"], row["symbols"]
        assert type(module) is str and type(symbols) is list
        assert all(type(symbol) is str for symbol in symbols)
        assert module not in result and symbols and len(set(symbols)) == len(symbols)
        result[module] = frozenset(cast(list[str], symbols))
    return result


_FAMILY_SYMBOLS = _symbols(_FAMILY["permitted_canonical_symbols"])


def _imported_targets(source_path: Path, package_name: str) -> set[str]:
    tree = ast.parse(source_path.read_text(encoding="utf-8"), filename=str(source_path))
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = importlib.util.resolve_name("." * node.level + base, package_name)
            if base:
                targets.add(base)
                targets.update(f"{base}.{alias.name}" for alias in node.names if alias.name != "*")
    return targets


def _module_map(root: Path, package: str) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        parts = path.relative_to(root).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        result[".".join((package, *parts))] = path
    return result


def _longest_module(target: str, known: Mapping[str, Path]) -> str | None:
    return max(
        (name for name in known if target == name or target.startswith(name + ".")),
        key=len,
        default=None,
    )


def _triton_reachable_shared_files() -> dict[str, Path]:
    triton_modules = _module_map(_TRITON_ROOT, _TRITON_PACKAGE)
    shared_modules = _module_map(_FAMILY_ROOT, _FAMILY_PACKAGE)
    pending: set[str] = set()
    for module_name, path in triton_modules.items():
        package_name = module_name if path.name == "__init__.py" else module_name.rpartition(".")[0]
        for target in _imported_targets(path, package_name):
            if target.startswith(_FAMILY_PACKAGE + ".") or target == _FAMILY_PACKAGE:
                resolved = _longest_module(target, shared_modules)
                if resolved is not None:
                    pending.add(resolved)
    visited: dict[str, Path] = {}
    while pending:
        name = pending.pop()
        if name in visited:
            continue
        path = shared_modules[name]
        visited[name] = path
        package_name = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for target in _imported_targets(path, package_name):
            if target.startswith(_FAMILY_PACKAGE + ".") or target == _FAMILY_PACKAGE:
                resolved = _longest_module(target, shared_modules)
                if resolved is not None and resolved not in visited:
                    pending.add(resolved)
    return visited


def _path_matches_owner(relative_path: str, owner_paths: list[str]) -> bool:
    return any(
        relative_path == owner or relative_path.startswith(owner + "/") for owner in owner_paths
    )


def _family_closure_seeds() -> frozenset[str]:
    """Use only explicit canonical permissions imported by Triton-reachable shared files."""
    reachable = _triton_reachable_shared_files()
    owner_rows = _FAMILY["permitted_canonical_import_owners"]
    seeds: set[str] = set()
    for name, path in reachable.items():
        relative_path = path.relative_to(_ROOT).as_posix()
        package_name = name if path.name == "__init__.py" else name.rpartition(".")[0]
        for target in _imported_targets(path, package_name):
            if not (target == CANONICAL or target.startswith(CANONICAL + ".")):
                continue
            matched = max(
                (
                    module
                    for module in _FAMILY_SYMBOLS
                    if target == module or target.startswith(module + ".")
                ),
                key=len,
                default=None,
            )
            if matched is None:
                continue
            matching_rows = [row for row in owner_rows if row["module"] == matched]
            assert not matching_rows or any(
                _path_matches_owner(relative_path, row["consumer_paths"]) for row in matching_rows
            ), f"{relative_path} imports {matched} outside permitted_canonical_import_owners"
            seeds.add(matched)
    return frozenset(seeds)


FAMILY_CANONICAL_CLOSURE_SEEDS: Final = _family_closure_seeds()
FAMILY_RNG_CANONICAL_SYMBOLS: Final[Mapping[str, frozenset[str]]] = {
    CANONICAL: frozenset({"random_number_generation"}),
    **{
        module: symbols
        for module, symbols in _FAMILY_SYMBOLS.items()
        if module == f"{CANONICAL}.random_number_generation"
        or module.startswith(f"{CANONICAL}.random_number_generation.")
    },
    # The owner changes, not the two-symbol, single-doorway numerical designation.
    f"{CANONICAL}.data_type.binary32": _FAMILY_SYMBOLS[f"{CANONICAL}.data_type.binary32"],
}
FAMILY_RNG_ARITHMETIC_MODULES: Final = frozenset({f"{CANONICAL}.data_type.binary32"})
DESIGNATED_CANONICAL_SYMBOLS: Final[Mapping[str, frozenset[str]]] = {
    **_symbols(_PYTHON["designated_symbols"]),
    # These metadata imports belong to the shared family, not producing helpers.
    **{
        module: _FAMILY_SYMBOLS[module]
        for module in (
            f"{CANONICAL}.runner.protocol.consumed_versions",
            f"{CANONICAL}.runner.suite.generation_source",
        )
    },
}
