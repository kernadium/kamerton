"""Python-family ownership of shared facades and permitted canonical checking imports."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from .architecture_edges_model import ArchitectureEdgeError
from .architecture_edges_python import PythonUnitSpec, python_file_roles

CANONICAL_PACKAGE = "kamerton_canonical"
PUBLIC_FACADE_ACCESS = "declared_public_facades"


def _validate_contained_path(
    root: Path, container: Path, relative: str, error_message: str
) -> Path:
    path = root / relative
    if (
        not relative
        or Path(relative).is_absolute()
        or ".." in Path(relative).parts
        or container not in path.parents
        or path.is_symlink()
        or not (path.is_file() or path.is_dir())
    ):
        raise ArchitectureEdgeError(error_message)
    return path


def validate_family_facade_paths(
    root: Path, package_root: Path, numeric: Mapping[str, object]
) -> tuple[tuple[Path, str], ...]:
    """Validate that every shared facade entry stays strictly inside the shared package root."""
    rows: list[tuple[Path, str]] = []
    for row in cast(list[Mapping[str, str]], numeric["facade_paths"]):
        relative = row["path"]
        path = root / relative
        if (
            not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
            or package_root not in path.parents
            or path.is_symlink()
        ):
            raise ArchitectureEdgeError(f"recorded path outside the package: {path}")
        rows.append((path, row["facade_id"]))
    return tuple(rows)


def _numeric_canonical_import_owners(
    root: Path, package_root: Path, numeric: Mapping[str, object]
) -> dict[str, frozenset[Path]]:
    """Bind selected checking symbols to declared family files/folders, locking the RNG doorway."""
    rng_module = f"{CANONICAL_PACKAGE}.random_number_generation"
    rng_owner = package_root / "random_number_generation.py"
    owners = {rng_module: frozenset({rng_owner})}
    modules = frozenset(cast(list[str], numeric.get("permitted_canonical_modules", [])))
    symbols = {
        cast(str, row["module"]): frozenset(cast(list[str], row["symbols"]))
        for row in cast(list[Mapping[str, object]], numeric.get("permitted_canonical_symbols", []))
    }
    for row in cast(
        list[Mapping[str, object]], numeric.get("permitted_canonical_import_owners", [])
    ):
        module, paths = row.get("module"), row.get("consumer_paths")
        has_symbol = "symbol" in row
        symbol = row.get("symbol")
        module_symbols = (
            symbols.get(module, frozenset()) if isinstance(module, str) else frozenset()
        )
        if (
            not isinstance(module, str)
            or module not in modules
            or not module_symbols
            or (has_symbol and (not isinstance(symbol, str) or symbol not in module_symbols))
            or not isinstance(paths, list)
            or not paths
            or any(not isinstance(path, str) for path in paths)
        ):
            raise ArchitectureEdgeError("family canonical owner requires a selected module/symbol")
        selected_paths = {
            _validate_contained_path(
                root,
                package_root,
                relative,
                "family canonical owner requires exact existing leaves",
            )
            for relative in cast(list[str], paths)
        }
        # This changes the exact arithmetic owner, not its sole family RNG doorway.
        rng_leaf = module == f"{CANONICAL_PACKAGE}.data_type.binary32"
        if (
            rng_leaf or module == rng_module or module.startswith(f"{rng_module}.")
        ) and selected_paths != {rng_owner}:
            raise ArchitectureEdgeError("family canonical owner cannot extend the RNG doorway")
        target_symbols = (cast(str, symbol),) if has_symbol else tuple(sorted(module_symbols))
        for item in target_symbols:
            target = f"{module}.{item}"
            owners[target] = owners.get(target, frozenset()) | frozenset(selected_paths)
        owners[module] = owners.get(module, frozenset()) | frozenset(selected_paths)
    return owners


def declared_public_family_designation(
    root: Path,
    numeric: Mapping[str, object],
    engine_id: str,
    engine_package_root: Path,
) -> tuple[frozenset[str], dict[str, frozenset[str]], dict[str, frozenset[Path]]]:
    """Derive public shared modules from declared facades plus explicit private exceptions."""
    package = cast(str, numeric["import_package"])
    package_root = root / cast(str, numeric["shared_root"])
    role_paths = validate_family_facade_paths(root, package_root, numeric)
    probe = PythonUnitSpec(
        package_name=package,
        package_root=package_root,
        role_paths=role_paths,
        package_roots={package: package_root},
        shared_names=frozenset(),
        engine_names=frozenset(),
        local_names=frozenset(),
    )
    public_modules: set[str] = {package}
    for file_role in python_file_roles(probe):
        if file_role.role is None:
            continue
        segments = file_role.module.split(".")
        if any(segment.startswith("_") for segment in segments):
            continue
        for length in range(1, len(segments) + 1):
            public_modules.add(".".join(segments[:length]))
    private_symbols: dict[str, frozenset[str]] = {}
    private_owners: dict[str, frozenset[Path]] = {}
    consumers = frozenset(cast(list[str], numeric.get("consumers", [])))
    for row in cast(list[Mapping[str, object]], numeric.get("private_symbol_exceptions", [])):
        row_engine = row.get("engine_id")
        if not isinstance(row_engine, str) or row_engine not in consumers:
            raise ArchitectureEdgeError(
                f"family private symbol exception names unknown consumer engine_id: {row_engine!r}"
            )
        if row_engine != engine_id:
            continue
        module = row.get("module")
        raw_symbols = row.get("symbols")
        raw_paths = row.get("consumer_paths")
        if (
            not isinstance(module, str)
            or module not in public_modules
            or not isinstance(raw_symbols, list)
            or not raw_symbols
            or any(not isinstance(item, str) for item in raw_symbols)
            or not isinstance(raw_paths, list)
            or not raw_paths
            or any(not isinstance(item, str) for item in raw_paths)
        ):
            raise ArchitectureEdgeError("family private symbol exception row is incomplete")
        selected = frozenset(
            _validate_contained_path(
                root,
                engine_package_root,
                relative,
                "family private symbol exception requires engine-local consumer paths",
            )
            for relative in cast(list[str], raw_paths)
        )
        symbol_set = frozenset(cast(list[str], raw_symbols))
        private_symbols[module] = private_symbols.get(module, frozenset()) | symbol_set
        for item in symbol_set:
            key = f"{module}.{item}"
            private_owners[key] = private_owners.get(key, frozenset()) | selected
    return frozenset(public_modules), private_symbols, private_owners
