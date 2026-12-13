"""Julia projection of the existing source-edge audit; parsing never evaluates source."""

from __future__ import annotations

import base64
import posixpath
import subprocess
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import cast

from kamerton_build import shared_tools

from ..coverage_execution.coverage_environment_hosts import selected_test_executable
from ..gate_registry import RegistryError
from ..manual_core.manual_core_optimizer_device_julia_lexical import (
    NATIVE_IMPORT_TARGET,
    parse_import_targets,
)
from ..source_ownership.source_ownership import SourceOwnershipEntry, owner_for_path
from .architecture_edges_julia_contracts import (
    _PACKAGE,
    _REGISTRY_MODULES,
    _REGISTRY_ROLE,
    _SEMANTIC_ROLE,
    _STANDARD,
    _closed_leaf_findings,
    _julia_role_maps,
    _registry_target,
    _resolve_julia_role,
    _shared_packages,
    _shared_semantic_modules,
)
from .architecture_edges_model import (
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    ROLE_COMPOSITION_ROOT,
    RULE_UNCLASSIFIED,
    ArchitectureEdgeError,
    DependencyTarget,
    EdgeFinding,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_units import LayoutInput, UnitAudit, migration_families

_RECORD_FIELDS = 4
_LOCAL_PACKAGES = (_PACKAGE,)


def _local_symbol(name: str) -> str:
    for package in _LOCAL_PACKAGES:
        if name.startswith(package + "."):
            return name.removeprefix(package + ".")
    return name


@dataclass(frozen=True)
class _JuliaSources:
    roles: Mapping[str, str]
    owners: Mapping[str, str]
    definitions: Mapping[str, set[str]]
    shared_modules: frozenset[str] = frozenset()
    declarations: Mapping[str, set[str]] = field(default_factory=dict)
    package_bindings: Mapping[str, set[str]] = field(default_factory=dict)


def _parse_sources(root: Path, paths: tuple[str, ...]) -> dict[str, list[tuple[str, int, str]]]:
    try:
        executable = selected_test_executable(root, "julia")
        environment = shared_tools.julia_child_environment(shared_tools.CHECKOUT_ROOT)
    except (RegistryError, shared_tools.SharedToolError) as error:
        raise ArchitectureEdgeError(
            "Julia parse-only architecture audit requires the pinned Julia: " + str(error)
        ) from error
    helper = root / "src/julia/Kamerton/source_audit.jl"
    if helper.is_symlink() or any((root / path).is_symlink() for path in paths):
        raise ArchitectureEdgeError("Julia parse-only audit refuses symbolic source aliases")
    process = subprocess.run(
        [
            executable,
            "--startup-file=no",
            "--history-file=no",
            "--project=@stdlib",
            "--threads=1",
            str(helper),
            "--dependencies",
            *(str(root / path) for path in paths),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
        env=environment,
    )
    if process.returncode or process.stderr:
        raise ArchitectureEdgeError("Julia source parser failed: " + process.stderr)
    result: dict[str, list[tuple[str, int, str]]] = {path: [] for path in paths}
    completed: set[int] = set()
    for line in process.stdout.splitlines():
        fields = line.split("\t")
        index = int(fields[0]) - 1
        if not 0 <= index < len(paths):
            raise ArchitectureEdgeError("Julia parser emitted an unknown source index")
        if fields[1] == "complete":
            completed.add(index)
        elif fields[1] == "error":
            raise ArchitectureEdgeError("Julia syntax was not parsed: " + paths[index])
        elif len(fields) == _RECORD_FIELDS and fields[1] in {
            "definition",
            "declaration",
            "body",
            "iteration",
            "reference",
            "include",
            "import",
            "unsupported",
        }:
            result[paths[index]].append(
                (fields[1], int(fields[2]), base64.b64decode(fields[3], validate=True).decode())
            )
        else:
            raise ArchitectureEdgeError("Julia parser emitted an unsupported record")
    if completed != set(range(len(paths))):
        raise ArchitectureEdgeError("Julia parser omitted a source completion")
    return result


def _source_target(
    path: str,
    owner: str,
    roles: Mapping[str, str],
    source_owner: str,
    shared_modules: frozenset[str] = frozenset(),
) -> DependencyTarget:
    if path in shared_modules:
        role = _REGISTRY_ROLE if path in _REGISTRY_MODULES else _SEMANTIC_ROLE
        return DependencyTarget(KIND_SHARED, path, role)
    if owner not in {source_owner, "shared"}:
        # One family module may reuse differing mechanisms only through declared interfaces.
        return DependencyTarget("engine", owner)
    return DependencyTarget(KIND_ROLE, path, roles[path])


def _reference_target(
    name: str,
    aliases: Mapping[str, str],
    sources: _JuliaSources,
    owner: str,
) -> DependencyTarget | None:
    segments = name.split(".")
    root = aliases.get(segments[0], segments[0])
    resolved = ".".join((root, *segments[1:]))
    package_root = resolved.partition(".")[0]
    if resolved in _LOCAL_PACKAGES:
        return DependencyTarget(KIND_ROLE, resolved, ROLE_COMPOSITION_ROOT)
    # Base.getindex extensions depend on Base, not on every other local Base.getindex
    # method. Explicit known stdlib namespaces cannot be rebound by those definitions.
    if package_root in _STANDARD:
        return DependencyTarget(KIND_STANDARD_LIBRARY, package_root)
    symbol = _local_symbol(resolved)
    candidates = (
        sources.package_bindings.get(resolved)
        or (
            sources.package_bindings.get(root, set()) if root != resolved and "." in root else set()
        )
        if sources.package_bindings and package_root in _LOCAL_PACKAGES
        else sources.declarations.get(symbol, sources.definitions.get(symbol, set()))
    )
    if candidates:
        targets = {
            DependencyTarget(
                target.kind, target.name if target.kind == KIND_SHARED else resolved, target.role
            )
            for path in candidates
            for target in (
                _source_target(
                    path, sources.owners[path], sources.roles, owner, sources.shared_modules
                ),
            )
        }
        return (
            next(iter(targets)) if len(targets) == 1 else DependencyTarget("unclassified", resolved)
        )
    if root in aliases.values() and package_root not in _LOCAL_PACKAGES:
        return DependencyTarget(KIND_EXTERNAL, package_root)
    if package_root in _LOCAL_PACKAGES:
        return DependencyTarget("unclassified", resolved)
    return None


def _import_edges(
    path: str, line: int, name: str, aliases: dict[str, str], sources: _JuliaSources
) -> tuple[list[SourceEdge], list[EdgeFinding]]:
    # Native syntax validates the complete statement, including Julia's mutating function names.
    targets = parse_import_targets(name.partition(" ")[2], target_pattern=NATIVE_IMPORT_TARGET)
    if targets is None:
        return [], [
            EdgeFinding(
                RULE_UNCLASSIFIED,
                path,
                line,
                "Julia import is ambiguous or unsupported",
                sources.roles[path],
                DependencyTarget("unsupported_import", name),
            )
        ]
    edges: list[SourceEdge] = []
    for item in targets:
        aliases[item.alias] = item.path
        imported = _reference_target(item.path, aliases, sources, sources.owners[path])
        if imported is not None:
            edges.append(SourceEdge(path, line, sources.roles[path], imported))
    return edges, []


def _file_edges(
    path: str,
    records: list[tuple[str, int, str]],
    sources: _JuliaSources,
) -> tuple[tuple[SourceEdge, ...], tuple[EdgeFinding, ...]]:
    edges: list[SourceEdge] = []
    findings: list[EdgeFinding] = []
    aliases: dict[str, str] = {
        name.removeprefix(package + "."): name
        for package in _LOCAL_PACKAGES
        if path.startswith("src/julia/" + package + "/")
        for name in sources.package_bindings
        if name.startswith(package + ".")
    }
    for category, line, name in records:
        findings.extend(
            replace(
                finding, source_role=sources.roles[path], target=DependencyTarget(category, name)
            )
            for finding in _closed_leaf_findings(path, category, line, name, sources.shared_modules)
        )
        target: DependencyTarget | None = None
        if category == "unsupported":
            findings.append(
                EdgeFinding(
                    RULE_UNCLASSIFIED,
                    path,
                    line,
                    name,
                    sources.roles[path],
                    DependencyTarget(category, name),
                )
            )
        elif category == "import":
            imported, errors = _import_edges(path, line, name, aliases, sources)
            edges.extend(imported)
            findings.extend(errors)
        elif category == "include":
            included = posixpath.normpath((PurePosixPath(path).parent / name).as_posix())
            if included not in sources.roles:
                findings.append(
                    EdgeFinding(
                        RULE_UNCLASSIFIED,
                        path,
                        line,
                        "Julia include has no exact classified source: " + included,
                        sources.roles[path],
                        DependencyTarget("include", included),
                    )
                )
            else:
                target = _source_target(
                    included,
                    sources.owners[included],
                    sources.roles,
                    sources.owners[path],
                    sources.shared_modules,
                )
                if sources.roles[path] == ROLE_COMPOSITION_ROOT and target.kind != KIND_SHARED:
                    target = DependencyTarget(KIND_ROLE, included, sources.roles[included])
        elif category == "reference":
            target = _reference_target(name, aliases, sources, sources.owners[path])
        if target is not None:
            target, errors = _registry_target(path, line, target)
            findings.extend(
                replace(finding, source_role=sources.roles[path], target=target)
                for finding in errors
            )
            edges.append(SourceEdge(path, line, sources.roles[path], target))
    return tuple(edges), tuple(findings)


def _semantic_roles(
    roles: dict[str, str],
    exact_roles: Mapping[str, str],
    dir_roles: Mapping[str, str],
    shared_modules: frozenset[str],
) -> dict[str, str]:
    resolved = dict(roles)
    for path in shared_modules:
        if path not in resolved and _resolve_julia_role(path, exact_roles, dir_roles) is None:
            raise ArchitectureEdgeError("Julia designated semantic leaf is absent from layout")
        role = _REGISTRY_ROLE if path in _REGISTRY_MODULES else _SEMANTIC_ROLE
        resolved[path] = "shared:" + role
    return resolved


def _package_bindings(
    parsed: Mapping[str, list[tuple[str, int, str]]],
    definitions: Mapping[str, set[str]],
    declarations: Mapping[str, set[str]],
    owners: Mapping[str, str] | None = None,
) -> dict[str, set[str]]:
    """Resolve the package namespace, including explicit shared imports."""
    bindings: dict[str, set[str]] = {}
    for package in _LOCAL_PACKAGES:
        prefix = "src/julia/" + package + "/"
        for name in definitions.keys() | declarations.keys():
            declared = {path for path in declarations.get(name, set()) if path.startswith(prefix)}
            defined = {path for path in definitions.get(name, set()) if path.startswith(prefix)}
            if declared:
                bindings[package + "." + name] = declared
            elif defined:
                shared_defined = (
                    {path for path in defined if owners.get(path) == "shared"}
                    if owners is not None and package == _PACKAGE
                    else set()
                )
                bindings[package + "." + name] = shared_defined or defined
    for package in _LOCAL_PACKAGES:
        module_path = f"src/julia/{package}/src/{package}.jl"
        for category, _line, statement in parsed.get(module_path, []):
            if category != "import":
                continue
            targets = parse_import_targets(
                statement.partition(" ")[2], target_pattern=NATIVE_IMPORT_TARGET
            )
            for target in targets or ():
                if target.path in bindings:
                    bindings[package + "." + target.alias] = bindings[target.path]
    return bindings


def _source_symbols(
    parsed: Mapping[str, list[tuple[str, int, str]]],
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    definitions: dict[str, set[str]] = defaultdict(set)
    declarations: dict[str, set[str]] = defaultdict(set)
    for path, records in parsed.items():
        for category, _line, name in records:
            if category == "definition":
                definitions[_local_symbol(name)].add(path)
            elif category == "declaration":
                declarations[_local_symbol(name)].add(path)
    return definitions, declarations


def _julia_actual_and_roles(
    root: Path,
    document: Mapping[str, object],
    exact_roles: Mapping[str, str],
    dir_roles: Mapping[str, str],
) -> tuple[set[str], dict[str, str], set[str]]:
    actual = {
        path.relative_to(root).as_posix()
        for package in _LOCAL_PACKAGES
        for directory in ("src", "ext", "bin")
        for path in (root / "src/julia" / package / directory).rglob("*.jl")
    }
    actual.update(
        path
        for path in cast(list[str], document["production_support_paths"])
        if path.endswith(".jl") and (root / path).is_file() and not (root / path).is_symlink()
    )
    resolved_roles: dict[str, str] = {}
    unclassified: set[str] = set()
    for path in sorted(actual):
        role = _resolve_julia_role(path, exact_roles, dir_roles)
        if role is None:
            unclassified.add(path)
        else:
            resolved_roles[path] = role
    unclassified.update(path for path in exact_roles if path.endswith(".jl") and path not in actual)
    unclassified.update(
        folder
        for folder in dir_roles
        if not (root / folder).is_dir() or (root / folder).is_symlink()
    )
    return actual, resolved_roles, unclassified


def audit_julia_layout(layout: LayoutInput) -> Iterator[UnitAudit | EdgeFinding]:
    shared_modules = _shared_semantic_modules(layout.decision)
    exact_roles, dir_roles = _julia_role_maps(layout.document)
    entries = tuple(
        SourceOwnershipEntry(row["path"], row["owner"])
        for row in cast(list[Mapping[str, str]], layout.document["source_ownership_entries"])
    )
    root = layout.repository_root
    actual, resolved_roles, unclassified = _julia_actual_and_roles(
        root, layout.document, exact_roles, dir_roles
    )
    roles = _semantic_roles(resolved_roles, exact_roles, dir_roles, shared_modules)
    owners = {path: owner_for_path(path, entries) for path in roles}
    if any(owners[path] != "shared" for path in shared_modules):
        raise ArchitectureEdgeError("Julia designated semantic leaf is not genuinely shared")
    for path in sorted(unclassified):
        yield EdgeFinding(
            RULE_UNCLASSIFIED,
            path,
            1,
            "Julia complete source census differs from designated layout",
        )
    parsed = _parse_sources(root, tuple(sorted(actual & roles.keys())))
    definitions, declarations = _source_symbols(parsed)
    borrowed_roles = frozenset(roles[path] for path in parsed if owners[path] == "shared")
    sources = _JuliaSources(
        roles,
        owners,
        definitions,
        shared_modules,
        declarations,
        _package_bindings(parsed, definitions, declarations, owners),
    )
    engine_owners = set(owners.values()) - {"shared"}
    registered_owners = {"engine:" + engine for engine in layout.registered}
    if engine_owners - registered_owners:
        raise ArchitectureEdgeError("Julia layout names an unregistered engine owner")
    if "julia" in layout.registered and not any(owners[path] == "engine:julia" for path in parsed):
        raise ArchitectureEdgeError("Registered Julia engine has no parsed owned sources")
    for owner in ("shared", *sorted(engine_owners)):
        paths = tuple(path for path in parsed if owners[path] == owner)
        engine = None if owner == "shared" else owner[7:]
        edges: list[SourceEdge] = []
        findings: list[EdgeFinding] = []
        for path in paths:
            observed, errors = _file_edges(path, parsed[path], sources)
            edges.extend(observed)
            findings.extend(errors)
        context = UnitContext(
            "julia_family" if engine is None else engine,
            "julia",
            engine,
            migration_families(layout.decision, engine),
            _shared_packages(shared_modules),
        )
        available = frozenset(roles[path] for path in paths) | borrowed_roles
        if engine is None:
            available |= {"shared"}
        yield UnitAudit(
            context,
            "designated Julia include-tree layout",
            layout.layout_path,
            len(paths),
            available,
            tuple(edges),
            tuple(findings),
        )
