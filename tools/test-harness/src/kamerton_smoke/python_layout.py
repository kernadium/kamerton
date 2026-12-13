"""Single-source validation and resolution for Python engine and comparison-anchor layouts.

Pure standard-library module imported lazily by ``kamerton_smoke.source_inputs`` (keeping
its five-module import seam), directly by ``kamerton_benchmark.runtime.python_source_closure``
(keeping benchmark source identity independent of ``kamerton_smoke.source_inputs``), and by
``kamerton_quality.package_layouts.python_comparison_anchors`` so ownership checks and
source-closure readers enforce one closed identity and parent-source-tree policy.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import PurePosixPath
from typing import Literal, cast

COMPARISON_ANCHOR_OWNER_PREFIX = "comparison_anchor:"
PYTHON_LAYOUT_SCHEMA = "kamerton.python-package-layout/v1"

_PEP503_SEPARATOR = re.compile(r"[-_.]+")
_DISTRIBUTION_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z", flags=re.ASCII)
_PRODUCER_ID = re.compile(r"[a-z][a-z0-9_]*\Z", flags=re.ASCII)
_ANCHOR_ROW_KEYS = frozenset({"anchor_id", "package"})
_ANCHOR_PACKAGE_KEYS = frozenset(
    {
        "distribution_name",
        "import_package",
        "owner",
        "production_root",
        "requires_python",
        "test_root",
    }
)
_MINIMUM_PYTHON_PRODUCTION_PARTS = 4
_PYTHON_PRODUCTION_ROOT_PARTS = 5
_MINIMUM_PYTHON_TEST_PARTS = 4
_MINIMUM_PYTHON_FOLDER_PARTS = 3
_RESERVED_IMPORT_PACKAGES = frozenset({"kamerton_canonical", "kamerton_python_shared"})
_RESERVED_DISTRIBUTIONS = frozenset({"kamerton-canonical", "kamerton-python-shared"})
_RESERVED_PROJECT_FOLDERS = frozenset({"src/python/shared"})
_RESERVED_ROOTS = ("canonical-reference/src", "src/python/shared/src")


class PythonLayoutError(ValueError):
    """Raised when ``spec/python-package-layout.json`` violates producer identity rules."""


@dataclass(frozen=True, slots=True)
class PythonComparisonAnchor:
    """One validated non-engine comparison anchor declared in the Python package layout."""

    anchor_id: str
    distribution_name: str
    import_package: str
    owner: str
    production_root: str
    requires_python: str
    test_root: str
    predicate_registrations: tuple[Mapping[str, object], ...] = ()


@dataclass(frozen=True, slots=True)
class PythonProducerPackage:
    """Resolved Python package identity from either ``engines`` or ``comparison_anchors``."""

    producer_id: str
    kind: Literal["engine", "comparison_anchor"]
    production_root: str
    versions_path: str


@dataclass(slots=True)
class _IdentityPool:
    engine_ids: set[str] = field(default_factory=set)
    anchor_ids: set[str] = field(default_factory=set)
    import_packages: set[str] = field(default_factory=lambda: set(_RESERVED_IMPORT_PACKAGES))
    distribution_names: set[str] = field(default_factory=lambda: set(_RESERVED_DISTRIBUTIONS))
    project_folders: set[str] = field(default_factory=lambda: set(_RESERVED_PROJECT_FOLDERS))
    roots: list[str] = field(default_factory=lambda: list(_RESERVED_ROOTS))


def normalize_distribution_name(name: str) -> str:
    """Normalize a Python distribution name according to PEP 503."""
    if not isinstance(name, str) or _DISTRIBUTION_NAME.fullmatch(name) is None:
        raise PythonLayoutError(f"invalid Python distribution_name: {name!r}")
    return _PEP503_SEPARATOR.sub("-", name).lower()


def _nonempty_text(record: Mapping[str, object], field_name: str, label: str) -> str:
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise PythonLayoutError(f"{label}.{field_name} must be a nonempty string")
    return value


def _canonical_relative_path(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise PythonLayoutError(f"{label} must be a nonempty canonical relative path")
    parsed = PurePosixPath(value)
    if (
        parsed.is_absolute()
        or parsed.as_posix() != value
        or any(part in ("", ".", "..") for part in parsed.parts)
        or any(char in value for char in ("\0", "\n", "\r", "\\"))
    ):
        raise PythonLayoutError(f"{label} is not a canonical relative path: {value!r}")
    return value


def _python_family_root(value: object, label: str, *, min_parts: int) -> str:
    path = _canonical_relative_path(value, label)
    parts = PurePosixPath(path).parts
    if parts[:2] != ("src", "python") or len(parts) < min_parts:
        raise PythonLayoutError(f"{label} must stay strictly under src/python/: {path!r}")
    return path


def _project_folder(path: str) -> str | None:
    parts = PurePosixPath(path).parts
    if parts[:2] == ("src", "python") and len(parts) >= _MINIMUM_PYTHON_FOLDER_PARTS:
        return "/".join(parts[:3])
    return None


def _record_project_folder(value: object, pool: _IdentityPool) -> None:
    if isinstance(value, str) and value:
        folder = _project_folder(value)
        if folder is not None:
            pool.project_folders.add(folder)


def _source_tree_roots(production_root: str) -> tuple[str, ...]:
    parsed = PurePosixPath(production_root)
    if len(parsed.parts) >= _MINIMUM_PYTHON_PRODUCTION_PARTS:
        return (parsed.parent.as_posix(), production_root)
    return (production_root,)


def _paths_overlap(first: str, second: str) -> bool:
    return first == second or first.startswith(f"{second}/") or second.startswith(f"{first}/")


def _record_package_identities(package: Mapping[str, object], pool: _IdentityPool) -> None:
    import_package = package.get("import_package")
    if isinstance(import_package, str) and import_package:
        pool.import_packages.add(import_package)
    distribution_name = package.get("distribution_name")
    if isinstance(distribution_name, str) and distribution_name:
        pool.distribution_names.add(normalize_distribution_name(distribution_name))
    production_root = package.get("production_root")
    if isinstance(production_root, str) and production_root:
        pool.roots.extend(_source_tree_roots(production_root))
        _record_project_folder(production_root, pool)
    test_root = package.get("test_root")
    if isinstance(test_root, str) and test_root:
        pool.roots.append(test_root)
        _record_project_folder(test_root, pool)


def _collect_engine_identities(raw_engines: object, pool: _IdentityPool) -> None:
    if not isinstance(raw_engines, list):
        return
    for item in raw_engines:
        if not isinstance(item, Mapping):
            continue
        engine = cast(Mapping[str, object], item)
        engine_id = engine.get("engine_id")
        if isinstance(engine_id, str) and engine_id:
            pool.engine_ids.add(engine_id)
        package = engine.get("package")
        if isinstance(package, Mapping):
            _record_package_identities(cast(Mapping[str, object], package), pool)
        executable = engine.get("executable")
        if isinstance(executable, Mapping):
            _record_project_folder(cast(Mapping[str, object], executable).get("project_path"), pool)


def _collect_consumer_identities(section: Mapping[str, object], pool: _IdentityPool) -> None:
    consumers = section.get("consumers")
    if isinstance(consumers, list):
        pool.engine_ids.update(item for item in consumers if isinstance(item, str) and item)
    consumer_packages = section.get("consumer_packages")
    if isinstance(consumer_packages, list):
        for consumer in consumer_packages:
            if not isinstance(consumer, Mapping):
                continue
            consumer_map = cast(Mapping[str, object], consumer)
            engine_id = consumer_map.get("engine_id")
            if isinstance(engine_id, str) and engine_id:
                pool.engine_ids.add(engine_id)
            _record_package_identities(consumer_map, pool)


def _collect_shared_identities(document: Mapping[str, object], pool: _IdentityPool) -> None:
    for section_key in ("shared_numeric_family_designation", "shared_python_designation"):
        raw_section = document.get(section_key)
        if not isinstance(raw_section, Mapping):
            continue
        section = cast(Mapping[str, object], raw_section)
        _record_package_identities(section, pool)
        shared_root = section.get("shared_root")
        if isinstance(shared_root, str) and shared_root:
            pool.roots.extend(_source_tree_roots(shared_root))
            _record_project_folder(shared_root, pool)
        _collect_consumer_identities(section, pool)


def _require_anchor_roots(
    anchor_id: str, package: Mapping[str, object], import_package: str, pkg_label: str
) -> tuple[str, str]:
    production_root = _python_family_root(
        package["production_root"],
        f"{pkg_label}.production_root",
        min_parts=_MINIMUM_PYTHON_PRODUCTION_PARTS,
    )
    prod_parts = PurePosixPath(production_root).parts
    if (
        len(prod_parts) != _PYTHON_PRODUCTION_ROOT_PARTS
        or prod_parts[3] != "src"
        or prod_parts[4] != import_package
    ):
        raise PythonLayoutError(
            f"comparison anchor {anchor_id!r} production_root must match "
            f"src/python/<name>/src/{import_package}: {production_root!r}"
        )
    test_root = _python_family_root(
        package["test_root"],
        f"{pkg_label}.test_root",
        min_parts=_MINIMUM_PYTHON_TEST_PARTS,
    )
    production_folder = _project_folder(production_root)
    test_folder = _project_folder(test_root)
    if production_folder is None or production_folder != test_folder:
        raise PythonLayoutError(
            f"comparison anchor {anchor_id!r} production_root and test_root must share one "
            f"src/python/<name> folder: {production_root!r} vs {test_root!r}"
        )
    if any(
        _paths_overlap(candidate, test_root) for candidate in _source_tree_roots(production_root)
    ):
        raise PythonLayoutError(
            f"comparison anchor {anchor_id!r} production_root source tree and test_root must be "
            f"disjoint: {production_root!r} vs {test_root!r}"
        )
    return production_root, test_root


def _parse_anchor_package(
    anchor_id: str, raw_package: object, pkg_label: str
) -> PythonComparisonAnchor:
    if not isinstance(raw_package, dict) or not all(isinstance(key, str) for key in raw_package):
        raise PythonLayoutError(f"{pkg_label} must be an object")
    package = cast(Mapping[str, object], raw_package)
    if set(package) != _ANCHOR_PACKAGE_KEYS:
        raise PythonLayoutError(
            f"{pkg_label} fields must be exactly {sorted(_ANCHOR_PACKAGE_KEYS)}"
        )
    distribution_name = _nonempty_text(package, "distribution_name", pkg_label)
    normalize_distribution_name(distribution_name)
    import_package = _nonempty_text(package, "import_package", pkg_label)
    if not import_package.isidentifier():
        raise PythonLayoutError(f"{pkg_label}.import_package is invalid: {import_package!r}")
    owner = _nonempty_text(package, "owner", pkg_label)
    expected_owner = f"{COMPARISON_ANCHOR_OWNER_PREFIX}{anchor_id}"
    if owner != expected_owner:
        raise PythonLayoutError(f"{pkg_label}.owner must be {expected_owner!r}, got {owner!r}")
    production_root, test_root = _require_anchor_roots(
        anchor_id, package, import_package, pkg_label
    )
    return PythonComparisonAnchor(
        anchor_id=anchor_id,
        distribution_name=distribution_name,
        import_package=import_package,
        owner=owner,
        production_root=production_root,
        requires_python=_nonempty_text(package, "requires_python", pkg_label),
        test_root=test_root,
    )


def _parse_anchor(raw: object, index: int, layout_path: str) -> PythonComparisonAnchor:
    label = f"{layout_path} comparison_anchors[{index}]"
    if not isinstance(raw, dict) or not all(isinstance(key, str) for key in raw):
        raise PythonLayoutError(f"{label} must be an object")
    record = cast(Mapping[str, object], raw)
    if set(record) not in (
        _ANCHOR_ROW_KEYS,
        _ANCHOR_ROW_KEYS | {"capability_predicate_registrations"},
    ):
        raise PythonLayoutError(
            f"{label} fields must identify a package and only optional capability registrations"
        )
    anchor_id = _nonempty_text(record, "anchor_id", label)
    if _PRODUCER_ID.fullmatch(anchor_id) is None:
        raise PythonLayoutError(f"{label}.anchor_id is invalid: {anchor_id!r}")
    package = _parse_anchor_package(anchor_id, record["package"], f"{label}.package")
    rows = record.get("capability_predicate_registrations", [])
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise PythonLayoutError(f"{label} capability registrations must be a list of objects")
    return replace(package, predicate_registrations=tuple(cast(list[Mapping[str, object]], rows)))


def _register_disjoint_anchor(anchor: PythonComparisonAnchor, pool: _IdentityPool) -> None:
    if anchor.anchor_id in pool.engine_ids:
        raise PythonLayoutError(
            f"comparison anchor {anchor.anchor_id!r} collides with a declared or registered engine"
        )
    if anchor.anchor_id in pool.anchor_ids:
        raise PythonLayoutError(f"duplicate comparison anchor_id: {anchor.anchor_id!r}")
    if anchor.import_package in pool.import_packages:
        raise PythonLayoutError(
            f"comparison anchor import_package collides with another package: "
            f"{anchor.import_package!r}"
        )
    normalized_distribution = normalize_distribution_name(anchor.distribution_name)
    if normalized_distribution in pool.distribution_names:
        raise PythonLayoutError(
            f"comparison anchor distribution_name collides with another package: "
            f"{anchor.distribution_name!r}"
        )
    anchor_folder = _project_folder(anchor.production_root)
    if anchor_folder is None or anchor_folder in pool.project_folders:
        raise PythonLayoutError(
            f"comparison anchor folder {anchor_folder!r} is already owned by an engine, "
            "shared package, or other anchor"
        )
    claimed_roots = (*_source_tree_roots(anchor.production_root), anchor.test_root)
    for root in claimed_roots:
        if any(_paths_overlap(root, other) for other in pool.roots):
            raise PythonLayoutError(
                f"comparison anchor root overlaps another declared root: {root!r}"
            )
    pool.anchor_ids.add(anchor.anchor_id)
    pool.import_packages.add(anchor.import_package)
    pool.distribution_names.add(normalized_distribution)
    pool.project_folders.add(anchor_folder)
    pool.roots.extend(claimed_roots)


def validate_python_comparison_anchors(
    document: Mapping[str, object],
    *,
    layout_path: str = "spec/python-package-layout.json",
    registered_engine_ids: Collection[str] = (),
) -> tuple[PythonComparisonAnchor, ...]:
    """Validate optional ``comparison_anchors`` with closed identity and parent-src disjointness."""
    if "comparison_anchors" not in document:
        return ()
    raw = document["comparison_anchors"]
    if not isinstance(raw, list):
        raise PythonLayoutError(f"{layout_path} comparison_anchors must be a list")
    pool = _IdentityPool(engine_ids=set(registered_engine_ids))
    _collect_engine_identities(document.get("engines"), pool)
    _collect_shared_identities(document, pool)
    anchors: list[PythonComparisonAnchor] = []
    for index, item in enumerate(raw):
        anchor = _parse_anchor(item, index, layout_path)
        _register_disjoint_anchor(anchor, pool)
        anchors.append(anchor)
    return tuple(anchors)


def _validated_engine_roots(layout: Mapping[str, object]) -> dict[str, str]:
    raw_engines = layout.get("engines")
    if not isinstance(raw_engines, list):
        raise PythonLayoutError("Python layout must declare an engines list")
    engine_roots: dict[str, str] = {}
    for row in raw_engines:
        if not isinstance(row, dict):
            raise PythonLayoutError("Python layout engine row must be a JSON object")
        engine_id = row.get("engine_id")
        if not isinstance(engine_id, str) or not engine_id:
            raise PythonLayoutError("Python layout engine row requires a nonempty engine_id")
        if engine_id in engine_roots:
            raise PythonLayoutError(f"duplicate Python engine_id in layout: {engine_id!r}")
        package = row.get("package")
        if not isinstance(package, dict):
            raise PythonLayoutError(f"Python engine {engine_id!r} requires a package object")
        if "owner" in package and package["owner"] != f"engine:{engine_id}":
            raise PythonLayoutError(
                f"Python engine {engine_id!r} has mismatched owner: {package['owner']!r}"
            )
        engine_roots[engine_id] = _python_family_root(
            package.get("production_root"),
            f"engine {engine_id!r} production_root",
            min_parts=_MINIMUM_PYTHON_PRODUCTION_PARTS,
        )
    return engine_roots


def resolve_python_producer_package(
    producer_id: str, layout: Mapping[str, object]
) -> PythonProducerPackage:
    """Validate layout uniqueness across engines/anchors and resolve one producer package."""
    if not isinstance(producer_id, str) or not producer_id:
        raise PythonLayoutError("Python producer identifier must be a nonempty string")
    anchors = validate_python_comparison_anchors(layout)
    engine_roots = _validated_engine_roots(layout)
    producers: dict[str, tuple[Literal["engine", "comparison_anchor"], str]] = {
        engine_id: ("engine", root) for engine_id, root in engine_roots.items()
    }
    for anchor in anchors:
        producers[anchor.anchor_id] = ("comparison_anchor", anchor.production_root)
    resolved = producers.get(producer_id)
    if resolved is None:
        raise PythonLayoutError(
            f"Python layout must declare exactly one package for producer {producer_id!r}"
        )
    kind, production_root = resolved
    declarations = layout.get("consumed_inputs")
    declaration = declarations.get(producer_id) if isinstance(declarations, dict) else None
    raw_versions = declaration.get("versions_path") if isinstance(declaration, dict) else None
    versions_path = _canonical_relative_path(
        raw_versions, f"consumed_inputs[{producer_id!r}].versions_path"
    )
    return PythonProducerPackage(producer_id, kind, production_root, versions_path)


__all__ = [
    "COMPARISON_ANCHOR_OWNER_PREFIX",
    "PYTHON_LAYOUT_SCHEMA",
    "PythonComparisonAnchor",
    "PythonLayoutError",
    "PythonProducerPackage",
    "normalize_distribution_name",
    "resolve_python_producer_package",
    "validate_python_comparison_anchors",
]
