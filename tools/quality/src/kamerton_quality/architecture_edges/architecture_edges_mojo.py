"""Designated Mojo layout/import/native-port follower of the existing edge matrix."""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from kamerton_smoke.mojo_source_inputs import validate_mojo_folder_path

from ..csharp.audit import mask_csharp_non_code
from ..manual_core.manual_core_optimizer_device_mojo import _blank_non_code, _imports
from .architecture_edges_model import (
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    ROLE_BACKEND_ADAPTER,
    ROLE_COMPOSITION_ROOT,
    RULE_ADAPTER_BOUNDARY,
    RULE_EXCEPTION_SCOPE,
    RULE_PACKAGE_REFERENCE,
    RULE_UNCLASSIFIED,
    RULE_UNIT_MISSING,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
    SharedPackage,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_units import LayoutInput, UnitAudit, migration_families


def _contained(root: Path, value: object) -> Path:
    if not isinstance(value, str):
        raise ArchitectureEdgeError("Mojo layout path is not a string")
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != "src":
        raise ArchitectureEdgeError(f"Mojo layout path is not repository-relative: {value}")
    result = root / path
    if result.is_symlink() or root.resolve() not in result.resolve().parents:
        raise ArchitectureEdgeError(f"Mojo layout path escapes repository: {value}")
    return result


def _is_mojo_test_root(relative: Path) -> bool:
    return bool(relative.parts) and relative.parts[0] == "tests"


def _inventory(layout: LayoutInput) -> tuple[EdgeFinding, ...]:
    """Discover actual native units; module-role scans own Mojo source completeness."""
    rows = cast(list[Mapping[str, object]], layout.document["native_source_roles"])
    declared = {_contained(layout.repository_root, row["path"]) for row in rows}
    family = _contained(layout.repository_root, layout.document["layout_root"])
    actual = {
        path
        for path in family.rglob("*.c")
        if path.is_file() and not _is_mojo_test_root(path.relative_to(family))
    }
    return tuple(
        EdgeFinding(
            RULE_PACKAGE_REFERENCE,
            path.relative_to(layout.repository_root).as_posix(),
            1,
            "Native production unit has no unique architecture role or is missing. "
            "Why: every compiled unit must obey the same dependency firewall. "
            "Fix its semantic native role; do not add a source checksum inventory or omit "
            "the file from a census. Complete source ownership is non-waivable.",
        )
        for path in sorted(actual ^ declared)
    )


@dataclass(frozen=True, slots=True)
class _RoleScope:
    root: Path
    layout_root: Path
    package: Path


def _validate_folder(
    scope: _RoleScope,
    value: object,
    *,
    allow_native: bool = False,
) -> Path:
    layout_rel = scope.layout_root.relative_to(scope.root).as_posix()
    package_rel = scope.package.relative_to(scope.root).as_posix()
    try:
        validated = validate_mojo_folder_path(
            value,
            root=scope.root,
            allow_native=allow_native,
            layout_root=layout_rel,
            package_root=package_rel,
        )
    except ValueError as error:
        raise ArchitectureEdgeError(str(error)) from error
    return scope.root / validated


def _validate_adapter_file(scope: _RoleScope, value: object) -> Path:
    path = _contained(scope.root, value)
    if (
        scope.package not in path.parents
        or path == scope.package / "__init__.mojo"
        or path.suffix != ".mojo"
        or _is_mojo_test_root(path.relative_to(scope.layout_root))
    ):
        raise ArchitectureEdgeError(f"Mojo backend adapter file is outside package scope: {value}")
    return path


def _collect_base_roles(
    layout: LayoutInput,
    engine: Mapping[str, object],
    scope: _RoleScope,
) -> tuple[list[tuple[Path, str]], set[Path], set[Path]]:
    rows: list[tuple[Path, str]] = []
    base_roots: set[Path] = set()
    shared_roots: set[Path] = set()
    raw_entries: list[tuple[object, str, bool]] = [
        (path, cast(str, facade["facade_id"]), False)
        for facade in cast(list[Mapping[str, object]], engine["facade_paths"])
        for path in cast(list[str], facade["paths"])
    ]
    raw_entries.extend(
        (shared["path"], "shared:cryptography", True)
        for shared in cast(list[Mapping[str, object]], layout.document["shared_packages"])
    )
    for raw_path, role, is_shared in raw_entries:
        folder = _validate_folder(scope, raw_path)
        if any(
            folder == existing or folder in existing.parents or existing in folder.parents
            for existing in base_roots
        ):
            raise ArchitectureEdgeError(f"Mojo folder ownership overlaps or duplicates: {raw_path}")
        base_roots.add(folder)
        if is_shared:
            shared_roots.add(folder)
        rows.append((folder, role))
    return rows, base_roots, shared_roots


def _collect_adapter_roles(
    engine: Mapping[str, object],
    scope: _RoleScope,
    base_roots: set[Path],
    shared_roots: set[Path],
) -> list[tuple[Path, str]]:
    seen = set(base_roots)
    rows: list[tuple[Path, str]] = []
    adapter_paths = [
        _validate_folder(scope, path) for path in cast(list[str], engine["backend_adapter_paths"])
    ]
    adapter_files = [
        _validate_adapter_file(scope, path)
        for path in cast(list[str], engine["backend_adapter_files"])
    ]
    for path in [*adapter_paths, *adapter_files]:
        if path in seen or any(shared in path.parents for shared in shared_roots):
            raise ArchitectureEdgeError(
                f"Mojo backend adapter path conflicts with base role: {path}"
            )
        seen.add(path)
        rows.append((path, ROLE_BACKEND_ADAPTER))
    return rows


def _roles(
    layout: LayoutInput,
    engine: Mapping[str, object],
    scope: _RoleScope,
) -> tuple[tuple[tuple[Path, str], ...], set[Path]]:
    base_rows, base_roots, shared_roots = _collect_base_roles(layout, engine, scope)
    adapter_rows = _collect_adapter_roles(engine, scope, base_roots, shared_roots)
    combined = [*base_rows, *adapter_rows]
    return tuple(sorted(combined, key=lambda row: len(row[0].parts), reverse=True)), base_roots


def _validate_consumed_source_folders(
    layout: LayoutInput,
    scope: _RoleScope,
    base_roots: set[Path],
) -> tuple[Path, ...]:
    consumed = layout.document.get("consumed_inputs")
    mojo_consumed = consumed.get("mojo") if isinstance(consumed, Mapping) else None
    if not isinstance(mojo_consumed, Mapping) or "source_folders" not in mojo_consumed:
        return ()
    raw_folders = mojo_consumed["source_folders"]
    if (
        not isinstance(raw_folders, list)
        or not raw_folders
        or any(not isinstance(item, str) for item in raw_folders)
    ):
        raise ArchitectureEdgeError(
            "Mojo consumed_inputs.mojo.source_folders must be a nonempty string list"
        )
    seen: set[Path] = set()
    for item in raw_folders:
        folder = _validate_folder(scope, item, allow_native=True)
        if folder in seen:
            raise ArchitectureEdgeError(f"Duplicate Mojo consumed source folder: {item}")
        seen.add(folder)
        if folder != scope.layout_root / "native" and folder not in base_roots:
            raise ArchitectureEdgeError(
                f"Mojo consumed source folder has no declared architecture role: {item}"
            )
    return tuple(sorted(seen))


def _missing_declared_path_findings(
    root: Path,
    roles: tuple[tuple[Path, str], ...],
    consumed_folders: tuple[Path, ...],
) -> list[EdgeFinding]:
    declared_folders = sorted(
        {*(path for path, _role in roles if path.suffix != ".mojo"), *consumed_folders}
    )
    findings = [
        EdgeFinding(
            RULE_UNCLASSIFIED,
            folder.relative_to(root).as_posix(),
            1,
            "Mojo declared folder does not exist",
        )
        for folder in declared_folders
        if not folder.is_dir() or folder.is_symlink()
    ]
    declared_files = sorted({path for path, _role in roles if path.suffix == ".mojo"})
    findings.extend(
        EdgeFinding(
            RULE_UNCLASSIFIED,
            path.relative_to(root).as_posix(),
            1,
            "Mojo declared backend adapter file does not exist",
        )
        for path in declared_files
        if not path.is_file() or path.is_symlink()
    )
    return findings


def _role(path: Path, roles: tuple[tuple[Path, str], ...], package: Path) -> str | None:
    if path == package / "__init__.mojo":
        return ROLE_COMPOSITION_ROOT
    return next((role for prefix, role in roles if path == prefix or prefix in path.parents), None)


def _is_optimizer_device_program(source_path: Path, package: Path) -> bool:
    return (package / "optimizer" / "device_program") in source_path.parents


def _target(
    reference: str,
    source_path: Path,
    package: Path,
    roles: tuple[tuple[Path, str], ...],
) -> DependencyTarget:
    if (
        reference.startswith("std.")
        or reference == "std"
        or reference
        in {
            "max.algorithm.parallelize",
            "max.gpu.block_dim",
            "max.gpu.block_idx",
            "max.gpu.thread_idx",
        }
        or (reference == "max.gpu.barrier" and _is_optimizer_device_program(source_path, package))
    ):
        # Compiler thread primitives and CPU work-scheduling parallelize sit under
        # max.* namespaces; block barriers stay scoped to the optimizer device
        # program role, and MAX host/runtime namespaces remain external backend
        # dependencies.
        return DependencyTarget(KIND_STANDARD_LIBRARY, reference)
    if (
        reference.startswith("max.")
        or reference == "max"
        or reference
        in {
            "layout.Coord",
            "layout.TileTensor",
            "layout.row_major",
            "linalg.matmul.matmul",
            "linalg.utils.elementwise_epilogue_type",
        }
    ):
        # MAX26.6 distributes these exact layout/GEMM imports in
        # max_mojo_libs, not Mojo's std namespace. Keep vendor attribution.
        return DependencyTarget(KIND_EXTERNAL, reference)
    parts = reference.split(".")
    if parts[0] != "kamerton_mojo":
        return DependencyTarget(KIND_UNCLASSIFIED, reference)
    while parts:
        candidate = package.joinpath(*parts[1:]) if len(parts) > 1 else package
        path = candidate.with_suffix(".mojo")
        if not path.is_file():
            path = candidate / "__init__.mojo"
        if path.is_file():
            role = _role(path, roles, package)
            if role == "shared:cryptography":
                return DependencyTarget(KIND_SHARED, reference, "cryptography")
            return DependencyTarget(KIND_ROLE if role else KIND_UNCLASSIFIED, reference, role or "")
        parts.pop()
    return DependencyTarget(KIND_UNCLASSIFIED, reference)


_ALTERNATIVE_NATIVE_TRANSPORTS = frozenset(
    {
        "src/mojo/native/max_gpu_query_transport.c",
        "src/mojo/native/max_gpu_query_transport_cpu_only.c",
    }
)


def _included_native_sources(path: Path) -> list[str]:
    raw, parent = path.read_text(), path.parent.resolve()
    uncommented = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", " ", raw)
    headers = [
        mask_csharp_non_code(header.read_text())
        for included in re.findall(r'^\s*#\s*include\s+"([^"]+)"', uncommented, re.MULTILINE)
        if (header := (path.parent / included).resolve()).is_file()
        and header.is_relative_to(parent)
    ]
    return [mask_csharp_non_code(raw), *headers]


def _native_symbols(layout: LayoutInput) -> dict[str, str]:
    symbols: dict[str, str] = {}
    definers: dict[str, set[str]] = {}
    for row in cast(list[Mapping[str, str]], layout.document["native_source_roles"]):
        relative = row["path"]
        for text in _included_native_sources(_contained(layout.repository_root, relative)):
            for match in re.finditer(r"\b(kamerton_mojo_[A-Za-z0-9_]+)\s*\([^;{}]*\)\s*\{", text):
                symbol = match[1]
                if symbol in symbols and symbols[symbol] != row["owner"]:
                    raise ArchitectureEdgeError("native symbol has ambiguous ownership")
                updated = definers.get(symbol, set()) | {relative}
                if len(updated) > 1 and frozenset(updated) != _ALTERNATIVE_NATIVE_TRANSPORTS:
                    raise ArchitectureEdgeError("native symbol has duplicate co-linked definition")
                symbols[symbol], definers[symbol] = row["owner"], updated
    return symbols


@dataclass(frozen=True, slots=True)
class _ScanContext:
    package: Path
    roles: tuple[tuple[Path, str], ...]
    symbols: Mapping[str, str]


def _file_edges(
    path: Path,
    role: str,
    layout: LayoutInput,
    scan: _ScanContext,
) -> tuple[SourceEdge, ...]:
    source = path.read_text()
    code = _blank_non_code(source)
    references, malformed = _imports(code)
    relative = path.relative_to(layout.repository_root).as_posix()
    edges = [
        SourceEdge(
            relative,
            item.line,
            role,
            _target(item.reference, path, scan.package, scan.roles),
        )
        for item in references
    ]
    if malformed:
        edges.append(
            SourceEdge(relative, 1, role, DependencyTarget(KIND_UNCLASSIFIED, "malformed import"))
        )
    for match in re.finditer(r"\bexternal_call\s*\[", code):
        remaining = source[match.end() :]
        literal = re.match(r'\s*"([A-Za-z_][A-Za-z0-9_]*)"\s*,', remaining)
        symbol = literal[1] if literal else "<dynamic native symbol>"
        owner = scan.symbols.get(symbol)
        # Already-used libc process identity and libm scalar ABI primitives.
        # This classifies a dependency, never a dtype/device capability fact.
        if symbol in {"getpid", "exp"}:
            target = DependencyTarget(KIND_STANDARD_LIBRARY, f"platform_native:{symbol}")
        elif symbol.startswith("kamerton_ryu_js_"):
            target = DependencyTarget(KIND_EXTERNAL, "ryu-js")
        elif owner:
            target = DependencyTarget(KIND_ROLE, symbol, owner)
        else:
            target = DependencyTarget(KIND_UNCLASSIFIED, symbol)
        edges.append(SourceEdge(relative, code.count("\n", 0, match.start()) + 1, role, target))
    return tuple(edges)


def _import_scope_findings(
    edges: tuple[SourceEdge, ...], layout: LayoutInput
) -> tuple[EdgeFinding, ...]:
    """Enforce exact selected Mojo runtime and consumer-port designations.

    These layout followers require the same protected ARCH artifact binding;
    a whole facade or MAX namespace cannot supply a named exception.
    """
    kernel_imports = cast(list[Mapping[str, str]], layout.document.get("device_kernel_imports", []))
    if any(
        row
        != {
            "path": "src/mojo/kamerton_mojo/kernels/max_gpu_graph.mojo",
            "reference": "max.gpu.sync.barrier",
        }
        for row in kernel_imports
    ):
        raise ArchitectureEdgeError("Mojo device-kernel designation is not the exact graph barrier")
    ports = cast(list[str], layout.document.get("optimizer_device_import_modules", []))
    if any(
        not isinstance(name, str)
        or not name.startswith("kamerton_mojo.optimizer.")
        or name.endswith(".")
        or ".." in name
        for name in ports
    ):
        raise ArchitectureEdgeError("Mojo optimizer-port designation is not an optimizer module")
    findings: list[EdgeFinding] = []
    for edge in edges:
        target = edge.target
        if (
            target.kind == KIND_EXTERNAL
            and target.name.startswith("max.")
            and edge.source_role not in {ROLE_BACKEND_ADAPTER, ROLE_COMPOSITION_ROOT}
            and {"path": edge.path, "reference": target.name} not in kernel_imports
        ):
            findings.append(
                EdgeFinding(
                    RULE_ADAPTER_BOUNDARY,
                    edge.path,
                    edge.line,
                    "MAX runtime import is outside its exact adapter/device designation",
                )
            )
        if (
            edge.source_role == ROLE_BACKEND_ADAPTER
            and target.kind == KIND_ROLE
            and target.role == "optimizer"
            and not any(target.name == name or target.name.startswith(name + ".") for name in ports)
        ):
            findings.append(
                EdgeFinding(
                    RULE_EXCEPTION_SCOPE,
                    edge.path,
                    edge.line,
                    "optimizer import is outside the exact consumer-port modules",
                )
            )
    return tuple(findings)


def audit_mojo_layout(layout: LayoutInput) -> Iterator[UnitAudit]:
    if layout.document.get("schema") != "kamerton.mojo-package-layout/v1":
        raise ArchitectureEdgeError("unsupported Mojo layout schema")
    layout_root = _contained(layout.repository_root, layout.document["layout_root"])
    inventory_findings = _inventory(layout)
    symbols = _native_symbols(layout)
    for engine in cast(list[Mapping[str, object]], layout.document["engines"]):
        engine_id = cast(str, engine["engine_id"])
        if engine_id not in layout.registered:
            continue
        package_row = cast(Mapping[str, object], engine["package"])
        package = _contained(layout.repository_root, package_row["production_root"])
        if layout_root not in package.parents:
            raise ArchitectureEdgeError("Mojo package root must sit inside layout_root")
        scope = _RoleScope(layout.repository_root, layout_root, package)
        roles, base_roots = _roles(layout, engine, scope)
        consumed_folders = _validate_consumed_source_folders(layout, scope, base_roots)
        scan = _ScanContext(package, roles, symbols)
        entry = _contained(
            layout.repository_root, cast(Mapping[str, object], engine["executable"])["source_path"]
        )
        files = tuple(
            sorted(
                path
                for path in layout_root.rglob("*.mojo")
                if path != entry and not _is_mojo_test_root(path.relative_to(layout_root))
            )
        )
        edges: list[SourceEdge] = []
        findings = [
            *inventory_findings,
            *_missing_declared_path_findings(layout.repository_root, roles, consumed_folders),
        ]
        present: set[str] = set()
        for path in files:
            role = _role(path, roles, package)
            if role is None:
                findings.append(
                    EdgeFinding(
                        RULE_UNCLASSIFIED,
                        path.relative_to(layout.repository_root).as_posix(),
                        1,
                        "Mojo production source has no recorded owner",
                    )
                )
                continue
            present.add(role)
            edges.extend(_file_edges(path, role, layout, scan))
        findings.extend(
            EdgeFinding(
                RULE_UNIT_MISSING,
                layout.layout_path,
                1,
                f"Mojo facade {facade} has no source",
            )
            for facade in layout.matrix.facades
            if facade not in present
        )
        if entry.is_file():
            edges.extend(_file_edges(entry, ROLE_COMPOSITION_ROOT, layout, scan))
        else:
            findings.append(EdgeFinding(RULE_UNIT_MISSING, str(entry), 1, "Mojo entry is missing"))
        findings.extend(_import_scope_findings(tuple(edges), layout))
        context = UnitContext(
            engine_id,
            "mojo",
            engine_id,
            migration_families(layout.decision, engine_id),
            {"cryptography": SharedPackage("mojo-cryptography")},
        )
        yield UnitAudit(
            context,
            layout.layout_path,
            cast(str, package_row["production_root"]),
            len(files) + 1,
            frozenset(present),
            tuple(edges),
            tuple(findings),
        )
