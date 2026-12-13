"""Audit units of the designated .NET package-layout record (schema v2).

Each registered engine is one unit whose source files take their facade role from the record's
``facade_paths`` (the executable project hosts the runner). Shared projects form one family unit.
A reference to a namespace is classified by the recorded project that declares it: the engine's
own facade, a shared project that the record names as one of this engine's facade paths, another
shared project, another engine's project, the base class library, or an external namespace.
Every production ``ProjectReference`` must be listed in ``project_dependency_edges`` and every
production ``PackageReference`` must be listed in that row's ``may_depend_on_packages``.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from .architecture_edges_csharp import (
    CSharpFamily,
    CSharpFile,
    file_references,
    is_standard_namespace,
    load_csharp_family,
    package_references,
    project_references,
)
from .architecture_edges_model import (
    KIND_ENGINE,
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    KIND_STANDARD_LIBRARY,
    KIND_UNCLASSIFIED,
    RULE_PACKAGE_REFERENCE,
    SHARED_ROLE_PREFIX,
    ArchitectureEdgeError,
    DependencyMatrix,
    DependencyTarget,
    EdgeFinding,
    SharedPackage,
    SourceEdge,
    UnitContext,
)
from .architecture_edges_units import (
    LayoutInput,
    UnitAudit,
    migration_families,
    relative_path,
    unclassified_file,
)

_SCHEMA = "kamerton.dotnet-package-layout/v1"
_PROJECT_ROOT = "Kamerton"
_RUNNER_SUPPORT_PREFIX = "shared_runner_support:"


@dataclass(frozen=True, slots=True)
class _Project:
    project_id: str
    path: Path
    owner: str


@dataclass(frozen=True, slots=True)
class _EngineMap:
    engine_id: str
    roots: tuple[tuple[Path, str], ...]

    def role_of(self, path: Path) -> str | None:
        for root, role in self.roots:
            if path == root or root in path.parents:
                return role
        return None


@dataclass(frozen=True, slots=True)
class _Family:
    """The parsed .NET family: projects, sources, engine facade maps and shared packages."""

    layout: LayoutInput
    projects: Mapping[str, _Project]
    sources: CSharpFamily
    engines: Mapping[str, _EngineMap]
    shared: Mapping[str, SharedPackage]


def _projects(repository_root: Path, document: Mapping[str, object]) -> dict[str, _Project]:
    return {
        row["id"]: _Project(row["id"], repository_root / row["path"], row["owner"])
        for row in cast(list[Mapping[str, str]], document["projects"])
        if row["kind"] == "production"
    }


def _engine_maps(
    repository_root: Path, document: Mapping[str, object], projects: Mapping[str, _Project]
) -> dict[str, _EngineMap]:
    maps: dict[str, _EngineMap] = {}
    for engine in cast(list[Mapping[str, object]], document["engines"]):
        rows = [
            (repository_root / row["path"], row["facade_id"])
            for row in cast(list[Mapping[str, str]], engine["facade_paths"])
        ]
        executable = cast(Mapping[str, str], engine["executable"])
        rows.append((projects[executable["project_id"]].path.parent, "runner"))
        rows.sort(key=lambda row: len(row[0].parts), reverse=True)
        engine_id = cast(str, engine["engine_id"])
        maps[engine_id] = _EngineMap(engine_id, tuple(rows))
    return maps


def _runner_support_engines(matrix: DependencyMatrix) -> dict[str, frozenset[str]]:
    return {
        exception.dependency.removeprefix(_RUNNER_SUPPORT_PREFIX): exception.engine_ids
        for exception in matrix.rows["runner"].exceptions
        if exception.dependency.startswith(_RUNNER_SUPPORT_PREFIX)
    }


def _shared_packages(
    projects: Mapping[str, _Project], matrix: DependencyMatrix, sources: CSharpFamily
) -> dict[str, SharedPackage]:
    runner_only = _runner_support_engines(matrix)
    packages: dict[str, SharedPackage] = {}
    for project in projects.values():
        if project.owner == "shared":
            namespaces = {
                row.namespace for row in sources.files if row.project_id == project.project_id
            }
            engines = next((runner_only[name] for name in namespaces if name in runner_only), None)
            packages[project.project_id] = SharedPackage(project.path.stem, engines)
    return packages


def _load_family(layout: LayoutInput) -> _Family:
    if layout.document.get("schema") != _SCHEMA:
        raise ArchitectureEdgeError(f"{layout.layout_path} schema is not supported")
    projects = _projects(layout.repository_root, layout.document)
    sources = load_csharp_family({key: value.path for key, value in projects.items()})
    return _Family(
        layout=layout,
        projects=projects,
        sources=sources,
        engines=_engine_maps(layout.repository_root, layout.document, projects),
        shared=_shared_packages(projects, layout.matrix, sources),
    )


class _Classifier:
    def __init__(self, family: _Family, engine: _EngineMap | None) -> None:
        self.family = family
        self.engine = engine
        owners = {f"engine:{engine_id}" for engine_id in family.engines}
        self.foreign_engines = owners - ({f"engine:{engine.engine_id}"} if engine else set())
        self.namespace_roles: dict[str, set[str]] = defaultdict(set)
        if engine is not None:
            for source in family.sources.files:
                role = engine.role_of(source.path)
                if role is not None:
                    self.namespace_roles[source.namespace].add(role)

    def _owner_projects(self, namespace: str) -> frozenset[str]:
        declared = self.family.sources.namespace_projects.get(namespace)
        if declared is not None:
            return declared
        return frozenset(
            project
            for name, owners in self.family.sources.namespace_projects.items()
            if name.startswith(f"{namespace}.")
            for project in owners
        )

    def classify(self, namespace: str) -> DependencyTarget:
        roles = self.namespace_roles.get(namespace, set())
        if len(roles) == 1:
            return DependencyTarget(KIND_ROLE, namespace, next(iter(roles)))
        owners = self._owner_projects(namespace)
        if roles or not owners:
            return _unowned_target(namespace, bool(roles))
        project_owners = {self.family.projects[project].owner for project in owners}
        if project_owners & self.foreign_engines:
            return DependencyTarget(KIND_ENGINE, namespace)
        if project_owners != {"shared"} or len(owners) != 1:
            return DependencyTarget(KIND_UNCLASSIFIED, namespace)
        project = next(iter(owners))
        path = self.family.projects[project].path.parent
        role = self.engine.role_of(path) if self.engine is not None else None
        if role is not None:
            return DependencyTarget(KIND_ROLE, namespace, role)
        return DependencyTarget(KIND_SHARED, namespace, project)


def _unowned_target(namespace: str, ambiguous_role: bool) -> DependencyTarget:
    if ambiguous_role:
        return DependencyTarget(KIND_UNCLASSIFIED, namespace)
    if is_standard_namespace(namespace):
        return DependencyTarget(KIND_STANDARD_LIBRARY, namespace.partition(".")[0])
    if namespace == _PROJECT_ROOT or namespace.startswith(f"{_PROJECT_ROOT}."):
        return DependencyTarget(KIND_UNCLASSIFIED, namespace)
    return DependencyTarget(KIND_EXTERNAL, namespace)


def _file_edges(
    repository_root: Path, classifier: _Classifier, source: CSharpFile, role: str
) -> Iterator[SourceEdge]:
    relative = relative_path(repository_root, source.path)
    for reference in file_references(classifier.family.sources, source):
        yield SourceEdge(relative, reference.line, role, classifier.classify(reference.namespace))


@dataclass(frozen=True, slots=True)
class _ProjectEdgesSpec:
    project_id: str
    project_path: Path
    project_label: str
    permitted_projects: frozenset[str]
    permitted_packages: frozenset[str]


def _check_project_edges(
    root: Path, recorded: Mapping[Path, str], spec: _ProjectEdgesSpec
) -> Iterator[EdgeFinding]:
    relative = relative_path(root, spec.project_path)
    for line, target in project_references(spec.project_path):
        target_id = recorded.get(target)
        if target_id is None or target_id not in spec.permitted_projects:
            message = f"{spec.project_id} -> {target_id or target.name} is not recorded"
            yield EdgeFinding(
                RULE_PACKAGE_REFERENCE,
                relative,
                line,
                message,
                spec.project_id,
                DependencyTarget("project", target_id or os.path.relpath(target, root)),
            )
    for line, name in package_references(spec.project_path):
        if name in spec.permitted_packages:
            continue
        message = f"{spec.project_label} {spec.project_id} references package {name}"
        yield EdgeFinding(
            RULE_PACKAGE_REFERENCE,
            relative,
            line,
            message,
            spec.project_id,
            DependencyTarget("package", name),
        )


def _reference_findings(family: _Family) -> Iterator[EdgeFinding]:
    root = family.layout.repository_root
    dependency_rows = cast(
        list[Mapping[str, object]], family.layout.document["project_dependency_edges"]
    )
    allowed = {
        cast(str, row["owner_project_id"]): frozenset(
            cast(list[str], row["may_depend_on_project_ids"])
        )
        for row in dependency_rows
    }
    allowed_packages = {
        cast(str, row["owner_project_id"]): frozenset(
            cast(list[str], row.get("may_depend_on_packages", []))
        )
        for row in dependency_rows
    }
    auxiliary_rows = cast(
        list[Mapping[str, object]], family.layout.document.get("auxiliary_projects", [])
    )
    recorded = {
        (root / cast(str, row["path"])).resolve(): cast(str, row["id"])
        for row in (
            *cast(list[Mapping[str, object]], family.layout.document["projects"]),
            *auxiliary_rows,
        )
    }
    for project in family.projects.values():
        yield from _check_project_edges(
            root,
            recorded,
            _ProjectEdgesSpec(
                project.project_id,
                project.path,
                "production project",
                allowed.get(project.project_id, frozenset()),
                allowed_packages.get(project.project_id, frozenset()),
            ),
        )
    for row in auxiliary_rows:
        label = (
            "auxiliary test project" if row.get("kind") == "auxiliary_test" else "auxiliary project"
        )
        yield from _check_project_edges(
            root,
            recorded,
            _ProjectEdgesSpec(
                cast(str, row["id"]),
                root / cast(str, row["path"]),
                label,
                frozenset(cast(list[str], row.get("may_depend_on_project_ids", []))),
                frozenset(cast(list[str], row.get("may_depend_on_packages", []))),
            ),
        )


def _engine_audit(family: _Family, engine: _EngineMap) -> UnitAudit:
    root = family.layout.repository_root
    classifier = _Classifier(family, engine)
    owner = f"engine:{engine.engine_id}"
    edges: list[SourceEdge] = []
    findings: list[EdgeFinding] = []
    roles: set[str] = {role for path, role in engine.roots if any(path.rglob("*.cs"))}
    files = [row for row in family.sources.files if family.projects[row.project_id].owner == owner]
    for source in files:
        role = engine.role_of(source.path)
        if role is None:
            findings.append(unclassified_file(root, source.path, "file outside facade paths"))
            continue
        edges.extend(_file_edges(root, classifier, source, role))
    context = UnitContext(
        engine.engine_id,
        "csharp_dotnet",
        engine.engine_id,
        migration_families(family.layout.decision, engine.engine_id),
        family.shared,
    )
    source_label = f"record {family.layout.layout_path}"
    return UnitAudit(
        context,
        source_label,
        family.layout.layout_path,
        len(files),
        frozenset(roles),
        tuple(edges),
        tuple(findings),
    )


def _shared_audit(family: _Family) -> UnitAudit:
    root = family.layout.repository_root
    classifier = _Classifier(family, None)
    edges: list[SourceEdge] = []
    files = [
        row for row in family.sources.files if family.projects[row.project_id].owner == "shared"
    ]
    for source in files:
        role = f"{SHARED_ROLE_PREFIX}{source.project_id}"
        edges.extend(
            edge
            for edge in _file_edges(root, classifier, source, role)
            if edge.target.kind != KIND_SHARED or edge.target.role != source.project_id
        )
    context = UnitContext("csharp_shared", "csharp_dotnet", None, frozenset(), family.shared)
    return UnitAudit(
        context,
        f"record {family.layout.layout_path} (shared projects)",
        family.layout.layout_path,
        len(files),
        frozenset({"shared"}),
        tuple(edges),
        tuple(_reference_findings(family)),
    )


def audit_csharp_layout(layout: LayoutInput) -> Iterator[UnitAudit]:
    """Audit every registered engine of the .NET layout plus its shared projects."""

    family = _load_family(layout)
    for engine_id, engine in sorted(family.engines.items()):
        if engine_id in layout.registered:
            yield _engine_audit(family, engine)
    yield _shared_audit(family)


__all__ = ["audit_csharp_layout"]
