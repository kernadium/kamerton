# Python unit ownership; owner=quality tools
"""Audit units derived from the engine registry and the ARCH-001-designated layout records.

A unit is one registered engine, one language family's shared packages, or the canonical reference.
Facade paths come from the designated layout record whenever it records them. The Rust layout
(``kamerton.rust-package-layout/v1``) and the canonical reference record none; for those two the
module-to-facade maps are explicit tooling constants, reported with every result as unrecorded so
that they cannot pass for recorded authority.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..manual_core._manual_core_scopes_native import _arch_engine_id
from ..package_layouts.python_comparison_anchors import validate_python_comparison_anchors
from ..package_layouts.python_routes import python_layout_routes
from . import architecture_edges_numeric_owners as _numeric_owners
from .architecture_edges_model import (
    ROLE_BACKEND_ADAPTER,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    DependencyMatrix,
    EdgeFinding,
    SharedPackage,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_python import PythonUnitSpec, python_file_edges, python_file_roles

CANONICAL_PACKAGE = _numeric_owners.CANONICAL_PACKAGE
_numeric_canonical_import_owners = _numeric_owners._numeric_canonical_import_owners

CANONICAL_UNIT_ID = "canonical_reference"
CANONICAL_ROOT = "canonical-reference/src/kamerton_canonical"
# Unrecorded: the canonical reference has no layout record. Its directories map by the snake_case
# correspondence that the Python layout candidate records for python_triton (kernels is plural).
CANONICAL_ROLES: Mapping[str, str] = {
    "configuration": "configuration",
    "data_type": "data_type",
    "diagnostics": "diagnostics",
    "engine": "engine",
    "kernels": "kernels",
    "optimizer": "optimizer",
    "random_number_generation": "random_number_generation",
    "runner": "runner",
    "tensorpack": "tensorpack",
}
_PYTHON_SCHEMA = "kamerton.python-package-layout/v1"


@dataclass(frozen=True, slots=True)
class LayoutInput:
    """One designated layout record and the governing inputs every unit audit needs."""

    repository_root: Path
    document: Mapping[str, object]
    layout_path: str
    registered: frozenset[str]
    decision: Mapping[str, object]
    matrix: DependencyMatrix


@dataclass(frozen=True, slots=True)
class UnitAudit:
    context: UnitContext
    map_source: str
    anchor: str
    file_count: int
    roles_with_sources: frozenset[str]
    edges: tuple[SourceEdge, ...]
    findings: tuple[EdgeFinding, ...]


def migration_families(decision: Mapping[str, object], engine_id: str | None) -> frozenset[str]:
    """Migration families whose ARCH-001 optimizer-device consumer row is bound to the engine."""

    normative = cast(Mapping[str, object], decision["normative_value"])
    ports = cast(Mapping[str, object], normative.get("optimizer_device_ports", {}))
    consumers = cast(list[Mapping[str, object]], ports.get("consumers", []))
    return frozenset(
        _arch_engine_id(row)
        for row in consumers
        if engine_id is not None and row.get("registered_engine_binding") == engine_id
    )


def relative_path(repository_root: Path, path: Path) -> str:
    return path.relative_to(repository_root).as_posix()


def unclassified_file(repository_root: Path, path: Path, reason: str) -> EdgeFinding:
    return EdgeFinding(RULE_UNCLASSIFIED, relative_path(repository_root, path), 1, reason)


def _local_names(*roots: Path) -> frozenset[str]:
    names: set[str] = set()
    for root in roots:
        if root.is_dir():
            names.update(
                entry.name.removesuffix(".py")
                for entry in root.iterdir()
                if entry.is_dir() or entry.suffix == ".py"
            )
    return frozenset(names)


def _tool_roots(repository_root: Path) -> tuple[Path, ...]:
    return tuple(sorted((repository_root / "tools").glob("*/src")))


def _unclassified_owner(target: str, unclassified: Mapping[str, object]) -> str | None:
    return next(
        (module for module in unclassified if target == module or target.startswith(f"{module}.")),
        None,
    )


def _missing_python_role_findings(
    repository_root: Path, role_paths: tuple[tuple[Path, str], ...]
) -> tuple[EdgeFinding, ...]:
    return tuple(
        EdgeFinding(
            RULE_UNCLASSIFIED,
            relative_path(repository_root, path),
            1,
            "recorded facade or backend-adapter path does not exist",
        )
        for path, _role in role_paths
        if path.is_symlink() or not (path.is_file() or path.is_dir())
    )


def _python_audit(
    repository_root: Path,
    spec: PythonUnitSpec,
    context: UnitContext,
    source: tuple[str, str],
    *,
    check_declared_paths: bool = False,
) -> UnitAudit:
    """Scan every module; imports of an unclassified module are counted on its own finding."""

    roles = python_file_roles(spec)
    unclassified = {row.module: row for row in roles if row.role is None}
    importers: dict[str, set[str]] = {module: set() for module in unclassified}
    edges: list[SourceEdge] = []
    for file_role in roles:
        for edge in python_file_edges(spec, file_role, repository_root):
            owner = _unclassified_owner(edge.target.name, unclassified)
            if owner is None:
                edges.append(edge)
            else:
                importers[owner].add(edge.path)
    missing_declared = (
        _missing_python_role_findings(repository_root, spec.role_paths)
        if check_declared_paths
        else ()
    )
    findings = (
        *missing_declared,
        *(
            unclassified_file(
                repository_root,
                row.path,
                f"module outside every recorded facade path, imported by {len(importers[module])}"
                " production module(s)",
            )
            for module, row in sorted(unclassified.items())
        ),
    )
    return UnitAudit(
        context=context,
        map_source=source[0],
        anchor=source[1],
        file_count=len(roles),
        roles_with_sources=frozenset(row.role for row in roles if row.role is not None),
        edges=tuple(edges),
        findings=findings,
    )


def audit_canonical_reference(
    repository_root: Path, engine_packages: Mapping[str, Path]
) -> UnitAudit:
    """Audit the canonical reference package against the unrecorded directory map."""

    package_root = repository_root / CANONICAL_ROOT
    role_paths = tuple(
        (package_root / f"{name}{suffix}", role)
        for name, role in CANONICAL_ROLES.items()
        for suffix in ("", ".py")
    )
    # The existing backend-free Git input primitive is shared only by these two
    # generation-metadata owners, never reference execution or engine producing code.
    metadata_package = "kamerton_smoke"
    metadata_module = metadata_package + ".source_inputs"
    # Reason: backend-free Git metadata; one exception for generation_source.py.
    # Owner: canonical generation-metadata owner. Covers project discovery and two locator symbols.
    locator_module, locator_owner = (
        metadata_package + ".process",
        package_root / "runner/suite/generation_source.py",
    )
    locator_symbols = frozenset({"StagedExecutableError", "selected_executable"})
    metadata_symbols = {
        "suite/generation_source.py": (
            "SourceInputError",
            "input_tree_file",
            "project_consumed_versions",
            "python_project_inputs",
            "untracked_input_candidates",
            "verified_input_tree",
        ),
        "selftest/selftest_generation.py": ("SourceInputError", "input_tree_file"),
    }
    owners = {
        symbol: frozenset(
            package_root / "runner" / name
            for name, symbols in metadata_symbols.items()
            if symbol in symbols
        )
        for symbol in {symbol for symbols in metadata_symbols.values() for symbol in symbols}
    }
    spec = PythonUnitSpec(
        package_name=CANONICAL_PACKAGE,
        package_root=package_root,
        role_paths=role_paths,
        package_roots={
            CANONICAL_PACKAGE: package_root,
            metadata_package: repository_root / "tools/test-harness/src" / metadata_package,
            **engine_packages,
        },
        shared_names=frozenset({metadata_package}),
        engine_names=frozenset(engine_packages),
        local_names=_local_names(
            package_root.parents[1], package_root.parent, *_tool_roots(repository_root)
        ),
        shared_symbols={metadata_module: frozenset(owners), locator_module: locator_symbols},
        shared_import_owners={
            metadata_module: frozenset[Path]().union(*owners.values()),
            **{f"{metadata_module}.{symbol}": paths for symbol, paths in owners.items()},
            locator_module: locator_owner,
            **{f"{locator_module}.{symbol}": locator_owner for symbol in locator_symbols},
        },
    )
    context = UnitContext(
        CANONICAL_UNIT_ID,
        "python",
        None,
        frozenset(),
        {
            metadata_package: SharedPackage(
                metadata_package, designated_modules=frozenset({metadata_module, locator_module})
            )
        },
    )
    label = "tooling constant (no canonical layout record)"
    return _python_audit(repository_root, spec, context, (label, CANONICAL_ROOT))


def _python_role_paths(
    repository_root: Path, engine: Mapping[str, object], package_root: Path
) -> tuple[tuple[Path, str], ...]:
    """Recorded facade and backend-adapter paths, exactly as recorded (file or directory)."""

    rows = [
        (repository_root / row["path"], row["facade_id"])
        for row in cast(list[Mapping[str, str]], engine["facade_paths"])
    ]
    rows.extend(
        (repository_root / path, ROLE_BACKEND_ADAPTER)
        for path in cast(list[str], engine.get("backend_adapter_paths", []))
    )
    outside = [path for path, _role in rows if package_root not in path.parents]
    if outside:
        raise ArchitectureEdgeError(f"recorded path outside the package: {outside[0]}")
    return tuple(rows)


def _validate_consumer_designation_rows(
    designation: Mapping[str, object], selected: list[Mapping[str, object]]
) -> None:
    """Refuse missing designation fields with the existing architecture error."""
    for record in (designation, *selected):
        rows = cast(list[Mapping[str, object]], record.get("designated_symbols", []))
        if any(not {"module", "symbols"}.issubset(row) for row in rows):
            raise ArchitectureEdgeError("canonical extension symbol row is incomplete")
    for record in selected:
        if "designated_symbols" not in record:
            raise ArchitectureEdgeError("canonical extension symbol inventory is absent")
        rows = cast(list[Mapping[str, object]], record.get("import_owners", []))
        if any(
            not {"module", "consumer_paths"}.issubset(row)
            or ("symbol" in row and not isinstance(row["symbol"], str))
            for row in rows
        ):
            raise ArchitectureEdgeError("canonical extension owner row is incomplete")


def _owner_row_target_symbols(
    row: Mapping[str, object], module: str, record_symbols: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...]:
    if "symbol" in row:
        symbol_name = cast(str, row["symbol"])
        if not symbol_name:
            raise ArchitectureEdgeError("canonical extension owner row symbol cannot be empty")
        return (symbol_name,)
    module_symbols = record_symbols.get(module, ())
    if not module_symbols:
        raise ArchitectureEdgeError(
            f"canonical extension owner row names module with no designated symbols: {module}"
        )
    return module_symbols


def _consumer_designation_for_engine(
    root: Path, designation: Mapping[str, object], engine_id: str
) -> tuple[frozenset[str], dict[str, frozenset[str]], dict[str, frozenset[Path]]]:
    """Extend selected leaves for one consumer without admitting them for its peers."""
    extensions = cast(list[Mapping[str, object]], designation.get("consumer_extensions", []))
    selected = [row for row in extensions if row.get("engine_id") == engine_id]
    if len(selected) > 1:
        raise ArchitectureEdgeError("canonical consumer extension must be unique per engine")
    _validate_consumer_designation_rows(designation, selected)
    modules = set(cast(list[str], designation.get("designated_modules", [])))
    symbols: dict[str, frozenset[str]] = {}
    owners: dict[str, frozenset[Path]] = {}
    for record in (designation, *selected):
        modules.update(cast(list[str], record.get("designated_modules", [])))
        for row in cast(list[Mapping[str, object]], record.get("designated_symbols", [])):
            module = cast(str, row["module"])
            symbols[module] = symbols.get(module, frozenset()) | frozenset(
                cast(list[str], row["symbols"])
            )
    for record in selected:
        record_symbols = {
            cast(str, row["module"]): tuple(cast(list[str], row["symbols"]))
            for row in cast(list[Mapping[str, object]], record["designated_symbols"])
        }
        for row in cast(list[Mapping[str, object]], record.get("import_owners", [])):
            module = cast(str, row["module"])
            paths = cast(list[str], row["consumer_paths"])
            if not paths or any(
                Path(path).is_absolute() or ".." in Path(path).parts for path in paths
            ):
                raise ArchitectureEdgeError("canonical extension requires exact relative owners")
            owner_paths = frozenset(root / path for path in paths)
            for item in _owner_row_target_symbols(row, module, record_symbols):
                target = f"{module}.{item}"
                owners[target] = owners.get(target, frozenset()) | owner_paths
        required = {
            f"{module}.{symbol}" for module, items in record_symbols.items() for symbol in items
        }
        if set(owners) != required:
            raise ArchitectureEdgeError("canonical extension owner leaves differ from its symbols")
    return frozenset(modules), symbols, owners


def _python_engine_spec(
    layout: LayoutInput, engine: Mapping[str, object], engine_packages: Mapping[str, Path]
) -> tuple[PythonUnitSpec, dict[str, SharedPackage]]:
    root = layout.repository_root
    engine_id = cast(str, engine["engine_id"])
    package = cast(Mapping[str, str], engine["package"])
    package_root = root / package["production_root"]
    designation = cast(Mapping[str, object], layout.document.get("shared_python_designation", {}))
    designated, canonical_symbols, canonical_owners = _consumer_designation_for_engine(
        root, designation, engine_id
    )
    if any(
        package_root not in entry.parents
        for entries in canonical_owners.values()
        for entry in entries
    ):
        raise ArchitectureEdgeError("canonical extension owner must stay inside engine package")
    shared = (
        {CANONICAL_PACKAGE: SharedPackage(CANONICAL_PACKAGE, designated_modules=designated)}
        if designated
        else {}
    )
    numeric = cast(
        Mapping[str, object], layout.document.get("shared_numeric_family_designation", {})
    )
    numeric_package = cast(str, numeric.get("import_package", ""))
    numeric_root = cast(str, numeric.get("shared_root", ""))
    public_shared_packages: frozenset[str] = frozenset()
    is_numeric_consumer = engine_id in cast(list[str], numeric.get("consumers", []))
    if numeric_package and numeric.get("consumer_access") == _numeric_owners.PUBLIC_FACADE_ACCESS:
        if is_numeric_consumer:
            numeric_modules, numeric_symbols, numeric_owners = (
                _numeric_owners.declared_public_family_designation(
                    root, numeric, engine_id, package_root
                )
            )
            public_shared_packages = frozenset({numeric_package})
        else:
            numeric_modules, numeric_symbols, numeric_owners = frozenset(), {}, {}
    else:
        numeric_modules, numeric_symbols, numeric_owners = _consumer_designation_for_engine(
            root, numeric, engine_id
        )
    consumers = {
        row["import_package"]: root / row["production_root"]
        for row in cast(list[Mapping[str, str]], numeric.get("consumer_packages", []))
    }
    package_roots = {**engine_packages, **consumers, CANONICAL_PACKAGE: root / CANONICAL_ROOT}
    if numeric_package:
        package_roots[numeric_package] = root / numeric_root
        shared[numeric_package] = SharedPackage(
            numeric_package,
            designated_modules=numeric_modules if is_numeric_consumer else frozenset(),
        )
    project_root = (root / cast(Mapping[str, str], engine["executable"])["project_path"]).parent
    own = package["import_package"]
    spec = PythonUnitSpec(
        package_name=own,
        package_root=package_root,
        role_paths=_python_role_paths(root, engine, package_root),
        package_roots=package_roots,
        shared_names=frozenset(shared),
        engine_names=frozenset(name for name in {*engine_packages, *consumers} if name != own),
        local_names=_local_names(
            project_root,
            package_root.parent,
            *((root / numeric_root).parent,) if numeric_root else (),
            *_tool_roots(root),
        ),
        shared_symbols={
            **canonical_symbols,
            **numeric_symbols,
        },
        shared_import_owners={**canonical_owners, **numeric_owners},
        public_shared_packages=public_shared_packages,
    )
    return spec, shared


def python_engine_packages(
    repository_root: Path, document: Mapping[str, object] | None
) -> dict[str, Path]:
    packages: dict[str, Path] = {}
    if document is not None:
        for engine in cast(list[Mapping[str, object]], document.get("engines", [])):
            package = cast(Mapping[str, str], engine["package"])
            packages[package["import_package"]] = repository_root / package["production_root"]
        for anchor in validate_python_comparison_anchors(document):
            packages[anchor.import_package] = repository_root / anchor.production_root
    return packages


def _audit_python_numeric_family(
    layout: LayoutInput, packages: Mapping[str, Path], numeric: Mapping[str, object]
) -> UnitAudit:
    """Use the existing unit scanner once for the single selected family owner."""

    root = layout.repository_root
    package = cast(str, numeric["import_package"])
    package_root = root / cast(str, numeric["shared_root"])
    consumers = {
        row["import_package"]: root / row["production_root"]
        for row in cast(list[Mapping[str, str]], numeric["consumer_packages"])
    }
    designated = frozenset(cast(list[str], numeric.get("permitted_canonical_modules", [])))
    shared = {CANONICAL_PACKAGE: SharedPackage(CANONICAL_PACKAGE, designated_modules=designated)}
    spec = PythonUnitSpec(
        package_name=package,
        package_root=package_root,
        role_paths=_numeric_owners.validate_family_facade_paths(root, package_root, numeric),
        package_roots={
            **packages,
            **consumers,
            CANONICAL_PACKAGE: root / CANONICAL_ROOT,
            package: package_root,
        },
        shared_names=frozenset(shared),
        engine_names=frozenset({*packages, *consumers}),
        local_names=_local_names(package_root.parent, *_tool_roots(root)),
        external_imports_permitted=False,
        shared_import_owners=_numeric_canonical_import_owners(root, package_root, numeric),
        external_import_names_by_role={
            role: frozenset(names)
            for role, names in cast(
                Mapping[str, list[str]], numeric.get("external_import_names_by_facade", {})
            ).items()
        },
        shared_symbols={
            cast(str, row["module"]): frozenset(cast(list[str], row["symbols"]))
            for row in cast(
                list[Mapping[str, object]], numeric.get("permitted_canonical_symbols", [])
            )
        },
    )
    context = UnitContext(
        "python_shared:numeric_initialization", "python", None, frozenset(), shared
    )
    source = (f"record {layout.layout_path}", layout.layout_path)
    return _python_audit(root, spec, context, source, check_declared_paths=True)


def audit_python_layout(layout: LayoutInput) -> Iterator[UnitAudit]:
    """Audit every registered engine recorded by the designated Python layout.

    Every engine row's recorded routes are read first, so a malformed route record refuses the
    whole layout before any unit is audited.
    """

    if layout.document.get("schema") != _PYTHON_SCHEMA:
        raise ArchitectureEdgeError(f"{layout.layout_path} schema is not supported")
    validate_python_comparison_anchors(
        layout.document, layout_path=layout.layout_path, registered_engine_ids=layout.registered
    )
    for engine in cast(list[Mapping[str, object]], layout.document["engines"]):
        python_layout_routes(engine)
    packages = python_engine_packages(layout.repository_root, layout.document)
    numeric = cast(
        Mapping[str, object], layout.document.get("shared_numeric_family_designation", {})
    )
    if numeric:
        yield _audit_python_numeric_family(layout, packages, numeric)
    for engine in cast(list[Mapping[str, object]], layout.document["engines"]):
        engine_id = cast(str, engine["engine_id"])
        if engine_id not in layout.registered:
            continue
        spec, shared = _python_engine_spec(layout, engine, packages)
        context = UnitContext(
            engine_id, "python", engine_id, migration_families(layout.decision, engine_id), shared
        )
        source = (f"record {layout.layout_path}", layout.layout_path)
        yield _python_audit(
            layout.repository_root, spec, context, source, check_declared_paths=True
        )


__all__ = [
    "CANONICAL_PACKAGE",
    "CANONICAL_ROLES",
    "CANONICAL_ROOT",
    "CANONICAL_UNIT_ID",
    "LayoutInput",
    "UnitAudit",
    "audit_canonical_reference",
    "audit_python_layout",
    "migration_families",
    "python_engine_packages",
    "relative_path",
    "unclassified_file",
]
