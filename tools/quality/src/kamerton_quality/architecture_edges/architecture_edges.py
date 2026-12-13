"""Source enforcement of the ARCH-001 allowed-edge matrix for every registered engine.

The expected units are derived from ``spec/engines.json`` and the layout records designated by
ARCH-001 ``architecture_conformance_artifacts``; the canonical reference is always audited. A
registered engine that no designated record declares, an applicable facade with no source, and a
unit that yields no audited edge are failures, never an empty pass.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from ..gate_registry import load_engine_ids, load_json_object
from .architecture_edges_codec_identity import audit_external_codec_identities
from .architecture_edges_cpp_units import audit_cpp_layout
from .architecture_edges_csharp_units import audit_csharp_layout
from .architecture_edges_julia import audit_julia_layout
from .architecture_edges_model import (
    KIND_EXTERNAL,
    KIND_ROLE,
    KIND_SHARED,
    RULE_UNIT_MISSING,
    SHARED_ROLE_PREFIX,
    ArchitectureEdgeError,
    DependencyMatrix,
    DependencyTarget,
    EdgeFinding,
    SourceEdge,
    evaluate_edge,
    load_dependency_matrix,
)
from .architecture_edges_mojo import audit_mojo_layout
from .architecture_edges_ratchet import (
    BASELINE_PATH,
    FindingIdentity,
    compare_baseline,
    finding_identity,
    load_baseline,
)
from .architecture_edges_rust_units import audit_rust_layout, rust_declared_engines
from .architecture_edges_units import (
    LayoutInput,
    UnitAudit,
    audit_canonical_reference,
    audit_python_layout,
    python_engine_packages,
)

ENGINE_REGISTRY = Path("spec/engines.json")
DECISION_PATH = Path("spec/decisions/ARCH-001.json")
_LAYOUT_PROJECTIONS = ("cpp", "csharp_dotnet", "julia", "mojo", "python", "rust")


@dataclass(frozen=True, slots=True)
class UnitSummary:
    unit_id: str
    projection_id: str
    engine_id: str | None
    map_source: str
    file_count: int
    edge_count: int


@dataclass(frozen=True, slots=True)
class EdgeObservation:
    """Admitted edges that ARCH-001 qualifies or leaves unadjudicated, aggregated for review."""

    unit_id: str
    category: str
    source_role: str
    target: str
    count: int
    example: str


@dataclass(frozen=True, slots=True)
class ArchitectureEdgeResult:
    status: str
    findings: tuple[EdgeFinding, ...]
    units: tuple[UnitSummary, ...]
    observations: tuple[EdgeObservation, ...]
    identities: tuple[FindingIdentity, ...] = ()

    def report(self) -> Mapping[str, object]:
        return {
            "findings": [
                {
                    "line": item.line,
                    "message": item.message,
                    "path": item.path,
                    "rule_id": item.rule_id,
                }
                for item in self.findings
            ],
            "observations": [
                {
                    "category": item.category,
                    "count": item.count,
                    "example": item.example,
                    "source_role": item.source_role,
                    "target": item.target,
                    "unit_id": item.unit_id,
                }
                for item in self.observations
            ],
            "status": self.status,
            "units": [
                {
                    "edge_count": item.edge_count,
                    "engine_id": item.engine_id,
                    "file_count": item.file_count,
                    "map_source": item.map_source,
                    "projection_id": item.projection_id,
                    "unit_id": item.unit_id,
                }
                for item in self.units
            ],
        }


def _designations(decision: Mapping[str, object]) -> dict[str, str]:
    normative = cast(Mapping[str, object], decision["normative_value"])
    rows = cast(list[Mapping[str, str]], normative.get("architecture_conformance_artifacts", []))
    designations = {row["projection_id"]: row["path"] for row in rows}
    unknown = set(designations) - set(_LAYOUT_PROJECTIONS)
    if unknown:
        raise ArchitectureEdgeError(f"no edge audit exists for projections {sorted(unknown)}")
    return designations


def _declared_engines(projection_id: str, document: Mapping[str, object]) -> frozenset[str]:
    if projection_id == "rust":
        return rust_declared_engines(document)
    return frozenset(
        cast(str, row["engine_id"]) for row in cast(list[Mapping[str, object]], document["engines"])
    )


def _applicable_facades(decision: Mapping[str, object], projection_id: str) -> frozenset[str]:
    normative = cast(Mapping[str, object], decision["normative_value"])
    for row in cast(list[Mapping[str, object]], normative["projection_facade_matrix"]):
        if row["projection_id"] == projection_id:
            return frozenset(cast(list[str], row["applicable"]))
    raise ArchitectureEdgeError(f"ARCH-001 has no projection row for {projection_id}")


def _registry_line(repository_root: Path, engine_id: str) -> int:
    text = (repository_root / ENGINE_REGISTRY).read_text(encoding="utf-8")
    return text.count("\n", 0, max(text.find(f'"{engine_id}"'), 0)) + 1


def _layout_units(
    repository_root: Path,
    decision: Mapping[str, object],
    matrix: DependencyMatrix,
    registered: frozenset[str],
) -> Iterator[UnitAudit | tuple[str, EdgeFinding]]:
    designations = _designations(decision)
    documents = {
        projection: load_json_object(repository_root / path)
        for projection, path in designations.items()
    }
    declared = {
        engine
        for projection, document in documents.items()
        for engine in _declared_engines(projection, document)
    }
    for engine_id in sorted(registered - declared):
        yield (
            "registry",
            EdgeFinding(
                RULE_UNIT_MISSING,
                ENGINE_REGISTRY.as_posix(),
                _registry_line(repository_root, engine_id),
                f"registered engine {engine_id} is absent from every designated "
                "architecture layout",
                "registry",
                DependencyTarget("engine", engine_id),
            ),
        )
    audits = {
        "cpp": audit_cpp_layout,
        "csharp_dotnet": audit_csharp_layout,
        "julia": audit_julia_layout,
        "python": audit_python_layout,
        "rust": audit_rust_layout,
        "mojo": audit_mojo_layout,
    }
    for projection, document in sorted(documents.items()):
        layout = LayoutInput(
            repository_root, document, designations[projection], registered, decision, matrix
        )
        for item in audits[projection](layout):
            yield (projection, item) if isinstance(item, EdgeFinding) else item
    python = documents.get("python")
    yield audit_canonical_reference(
        repository_root, python_engine_packages(repository_root, python)
    )
    for finding in audit_external_codec_identities(repository_root, decision):
        yield ("rust", finding)


def _completeness(decision: Mapping[str, object], unit: UnitAudit) -> Iterator[EdgeFinding]:
    """An empty unit, an engine unit with no edge, or an applicable facade without source fails."""

    unit_id = unit.context.unit_id
    if unit.file_count == 0:
        yield EdgeFinding(
            RULE_UNIT_MISSING,
            unit.anchor,
            1,
            f"{unit_id} audited no source file",
            "unit",
            DependencyTarget("completeness", "source_file"),
        )
    if (
        "shared" in unit.roles_with_sources
        or any(role.startswith(SHARED_ROLE_PREFIX) for role in unit.roles_with_sources)
        or unit_id.startswith(("rust_shared:", "cpp_shared:", "python_shared:"))
    ):
        return
    if not unit.edges:
        yield EdgeFinding(
            RULE_UNIT_MISSING,
            unit.anchor,
            1,
            f"{unit_id} audited no edge",
            "unit",
            DependencyTarget("completeness", "edge"),
        )
    for facade in sorted(_applicable_facades(decision, unit.context.projection_id)):
        if facade not in unit.roles_with_sources:
            message = f"{unit_id} applicable facade {facade} has no classified source"
            yield EdgeFinding(
                RULE_UNIT_MISSING,
                unit.anchor,
                1,
                message,
                facade,
                DependencyTarget("completeness", "facade", facade),
            )


def _observation_category(matrix: DependencyMatrix, edge: SourceEdge) -> str | None:
    kind = edge.target.kind
    if kind == KIND_SHARED:
        return "shared_package"
    if kind == KIND_EXTERNAL:
        codecs = (codec for codec in matrix.codecs if edge.target.name in codec.import_names)
        return "named_exception" if any(codecs) else "external_unadjudicated"
    row = matrix.rows.get(edge.source_role)
    if kind == KIND_ROLE and row is not None and edge.target.role in row.qualified_roles:
        return "qualified_category"
    return None


def _observations(
    matrix: DependencyMatrix, unit: UnitAudit, admitted: list[SourceEdge]
) -> Iterator[EdgeObservation]:
    counts: Counter[tuple[str, str, str]] = Counter()
    examples: dict[tuple[str, str, str], str] = {}
    for edge in admitted:
        category = _observation_category(matrix, edge)
        if category is None:
            continue
        label = edge.target.role if category == "qualified_category" else edge.target.name
        key = (category, edge.source_role, label)
        counts[key] += 1
        examples.setdefault(key, f"{edge.path}:{edge.line}")
    for (category, source_role, label), count in sorted(counts.items()):
        yield EdgeObservation(
            unit.context.unit_id,
            category,
            source_role,
            label,
            count,
            examples[(category, source_role, label)],
        )


def check_architecture_edges(repository_root: Path) -> ArchitectureEdgeResult:
    """Audit every registered engine and the canonical reference against ARCH-001."""

    root = repository_root.resolve(strict=True)
    decision = load_json_object(root / DECISION_PATH)
    matrix = load_dependency_matrix(decision)
    registered = frozenset(load_engine_ids(root / ENGINE_REGISTRY))
    findings: list[EdgeFinding] = []
    units: list[UnitSummary] = []
    observations: list[EdgeObservation] = []
    identities: list[FindingIdentity] = []
    for item in _layout_units(root, decision, matrix, registered):
        if isinstance(item, tuple):
            projection, layout_finding = item
            findings.append(layout_finding)
            identities.append(finding_identity(f"layout:{projection}", projection, layout_finding))
            continue
        unit_findings = [*item.findings, *_completeness(decision, item)]
        admitted: list[SourceEdge] = []
        for edge in item.edges:
            finding = evaluate_edge(matrix, item.context, edge)
            if finding is None:
                admitted.append(edge)
            else:
                unit_findings.append(finding)
        findings.extend(unit_findings)
        identities.extend(
            finding_identity(item.context.unit_id, item.context.projection_id, finding)
            for finding in unit_findings
        )
        observations.extend(_observations(matrix, item, admitted))
        units.append(
            UnitSummary(
                item.context.unit_id,
                item.context.projection_id,
                item.context.engine_id,
                item.map_source,
                item.file_count,
                len(item.edges),
            )
        )
    unique = tuple(
        sorted(set(findings), key=lambda row: (row.path, row.line, row.rule_id, row.message))
    )
    return ArchitectureEdgeResult(
        "failed" if unique else "passed",
        unique,
        tuple(units),
        tuple(observations),
        tuple(identities),
    )


def write_report(result: ArchitectureEdgeResult, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result.report(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def run_gate(repository_root: Path) -> bool:
    """Enforce the reviewed known list and the diagnostic's zero-allowance C++ unit."""

    try:
        result = check_architecture_edges(repository_root)
    except ArchitectureEdgeError as error:
        print(f"architecture edges failed: {error}", file=sys.stderr)
        return False
    write_report(result, repository_root / "build/quality/architecture-edges.json")
    for finding in result.findings:
        print(finding.render(), file=sys.stderr)
    try:
        differences = compare_baseline(
            result.identities, load_baseline(repository_root / BASELINE_PATH)
        )
    except ArchitectureEdgeError as error:
        print(f"architecture ratchet failed: {error}", file=sys.stderr)
        return False
    for difference in differences:
        print(difference, file=sys.stderr)
    status = "failed" if differences else "passed"
    print(f"architecture ratchet {status}: {len(result.units)} audited units; raw={result.status}")
    return not differences


def _run_report(arguments: argparse.Namespace) -> int:
    root = cast(Path, arguments.repository_root).resolve()
    result = check_architecture_edges(root)
    write_report(result, root / cast(Path, arguments.output))
    for finding in result.findings:
        print(finding.render(), file=sys.stderr)
    print(
        f"architecture edges {result.status}: {len(result.findings)} finding(s), "
        f"{len(result.units)} unit(s), {sum(unit.edge_count for unit in result.units)} edge(s)"
    )
    return 0 if result.status == "passed" else 1


def register_commands(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the report command that writes every finding, unit and review observation."""

    parser = commands.add_parser("architecture-edges")
    parser.add_argument("--repository-root", type=Path, default=Path())
    parser.add_argument(
        "--output", type=Path, default=Path("build/quality/architecture-edges.json")
    )
    parser.set_defaults(handler=_run_report)


__all__ = [
    "ArchitectureEdgeResult",
    "EdgeObservation",
    "UnitSummary",
    "check_architecture_edges",
    "register_commands",
    "run_gate",
    "write_report",
]
