"""Registered C# production and test root resolution, including auxiliary layout entries."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

from ..gate_registry import RegistryError, contained_path, load_json_object


def _roots(repository_root: Path, value: object, label: str) -> tuple[Path, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(item, str) for item in value):
        raise RegistryError(f"{label} must be a nonempty string array")
    raw_roots = cast(list[str], value)
    if len(raw_roots) != len(set(raw_roots)):
        raise RegistryError(f"{label} contains duplicates")
    return tuple(contained_path(repository_root, root, label) for root in raw_roots)


def _auxiliary_layout_roots(repository_root: Path) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    layout_path = repository_root / "spec/dotnet-package-layout.json"
    if layout_path.is_symlink() or not layout_path.is_file():
        raise RegistryError("dotnet package layout is missing or not a regular file")
    document = load_json_object(layout_path)
    if "auxiliary_projects" not in document:
        return (), ()
    raw = document["auxiliary_projects"]
    if not isinstance(raw, list):
        raise RegistryError("dotnet auxiliary_projects must be an array")
    production: list[Path] = []
    tests: list[Path] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("path"), str):
            raise RegistryError("dotnet auxiliary_projects entry must be an object with path")
        kind = item.get("kind")
        if kind not in {"auxiliary", "auxiliary_test"}:
            raise RegistryError(f"unsupported dotnet auxiliary project kind: {kind!r}")
        root = contained_path(repository_root, Path(item["path"]).parent.as_posix(), "auxiliary")
        (tests if kind == "auxiliary_test" else production).append(root)
    return tuple(production), tuple(tests)


def _require_disjoint_roots(roots: tuple[Path, ...], message: str) -> None:
    resolved = tuple(root.resolve() for root in roots)
    for index, left in enumerate(resolved):
        for right in resolved[index + 1 :]:
            if left.is_relative_to(right) or right.is_relative_to(left):
                raise RegistryError(message)


def _merge_unique_roots(
    primary: tuple[Path, ...], auxiliary: tuple[Path, ...], label: str
) -> tuple[Path, ...]:
    combined = (*primary, *auxiliary)
    _require_disjoint_roots(combined, f"{label} contains duplicate or overlapping auxiliary roots")
    return combined


def registered_csharp_test_roots(
    repository_root: Path, csharp: Mapping[str, object]
) -> tuple[Path, ...]:
    """Return every registered C# test root, including declared auxiliary_test roots."""
    _, aux_tests = _auxiliary_layout_roots(repository_root)
    return _merge_unique_roots(
        _roots(repository_root, csharp.get("test_roots"), "test_roots"), aux_tests, "test_roots"
    )


def registered_csharp_roots(
    repository_root: Path, csharp: Mapping[str, object]
) -> tuple[tuple[Path, ...], tuple[Path, ...]]:
    """Return disjoint registered C# production and test roots, including auxiliaries."""
    aux_production, _ = _auxiliary_layout_roots(repository_root)
    production_roots = _merge_unique_roots(
        _roots(repository_root, csharp.get("production_roots"), "production_roots"),
        aux_production,
        "production_roots",
    )
    test_roots = registered_csharp_test_roots(repository_root, csharp)
    _require_disjoint_roots(
        (*production_roots, *test_roots), "production_roots and test_roots must be disjoint"
    )
    return production_roots, test_roots


__all__ = ["registered_csharp_roots", "registered_csharp_test_roots"]
