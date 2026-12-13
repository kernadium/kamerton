"""Use the installed family ownership reader and python_triton's recorded consumer closure."""

from __future__ import annotations

import importlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

from tests.architecture.canonical_closure_test_support import (
    FAMILY,
    REPOSITORY_ROOT,
    family_production_modules,
)

if TYPE_CHECKING:
    from kamerton_quality.architecture_edges.architecture_edges_model import (
        DependencyMatrix,
        EdgeFinding,
    )
    from kamerton_quality.architecture_edges.architecture_edges_units import UnitAudit


def _architecture_tool(module: str) -> ModuleType:
    """A scoped test-only doorway to the architecture tool, imported only when a test runs."""
    # The Triton runtime collects this module but lacks the quality tools; the host row runs it.
    return importlib.import_module(f"kamerton_quality.architecture_edges.{module}")


def _family_audit() -> tuple[Mapping[str, object], DependencyMatrix, UnitAudit]:
    model = _architecture_tool("architecture_edges_model")
    units = _architecture_tool("architecture_edges_units")
    layout_path = "spec/python-package-layout.json"
    layout: Mapping[str, object] = json.loads((REPOSITORY_ROOT / layout_path).read_bytes())
    decision = json.loads((REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    matrix = cast("DependencyMatrix", model.load_dependency_matrix(decision))
    engines = cast(list[Mapping[str, str]], layout["engines"])
    audit: UnitAudit = next(
        units.audit_python_layout(
            units.LayoutInput(
                REPOSITORY_ROOT,
                layout,
                layout_path,
                frozenset(engine["engine_id"] for engine in engines),
                decision,
                matrix,
            )
        )
    )
    assert audit.context.unit_id == "python_shared:numeric_initialization"
    return layout, matrix, audit


def family_ownership_findings() -> tuple[EdgeFinding, ...]:
    """Census every family file against the real per-leaf symbol and owner restrictions."""
    _layout, matrix, audit = _family_audit()
    evaluate_edge = _architecture_tool("architecture_edges_model").evaluate_edge
    return (
        *audit.findings,
        *(
            finding
            for edge in audit.edges
            if (finding := evaluate_edge(matrix, audit.context, edge)) is not None
        ),
    )


def triton_family_consumer_modules() -> tuple[tuple[str, Path], ...]:
    """Follow real static Triton-to-family imports and their transitive family edges."""
    layout, matrix, audit = _family_audit()
    units = _architecture_tool("architecture_edges_units")
    decision = json.loads((REPOSITORY_ROOT / "spec/decisions/ARCH-001.json").read_bytes())
    triton_audit: UnitAudit = next(
        row
        for row in units.audit_python_layout(
            units.LayoutInput(
                REPOSITORY_ROOT,
                layout,
                "spec/python-package-layout.json",
                frozenset({"python_triton"}),
                decision,
                matrix,
            )
        )
        if row.context.unit_id == "python_triton"
    )
    modules = dict(family_production_modules())
    paths = {path.relative_to(REPOSITORY_ROOT).as_posix(): name for name, path in modules.items()}
    dependencies: dict[str, set[str]] = {name: set() for name in modules}
    for edge in audit.edges:
        if not edge.target.name.startswith(FAMILY + "."):
            continue
        target = max(
            (
                name
                for name in modules
                if edge.target.name == name or edge.target.name.startswith(name + ".")
            ),
            key=len,
            default=None,
        )
        if target is not None:
            dependencies[paths[edge.path]].add(target)
    pending: set[str] = set()
    for edge in triton_audit.edges:
        if not (edge.target.name == FAMILY or edge.target.name.startswith(FAMILY + ".")):
            continue
        target = max(
            (
                name
                for name in modules
                if edge.target.name == name or edge.target.name.startswith(name + ".")
            ),
            key=len,
            default=None,
        )
        if target is not None:
            pending.add(target)
    visited: set[str] = set()
    while pending:
        name = pending.pop()
        if name not in visited:
            visited.add(name)
            pending.update(dependencies[name] - visited)
    return tuple((name, modules[name]) for name in sorted(visited))
