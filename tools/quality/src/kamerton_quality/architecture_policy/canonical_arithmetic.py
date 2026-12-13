"""The one canonical arithmetic leaf; no engine/family or general role allowance."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..architecture_edges.architecture_edges_model import SourceEdge, UnitContext


@dataclass(frozen=True, slots=True)
class CanonicalArithmeticBoundary:
    unit_id: str
    module: str
    external_module: str
    external_version: str

    def permits_project(self, unit: UnitContext, edge: SourceEdge) -> bool:
        """Only canonical RNG may use the exact moved data-type module."""
        return (
            unit.unit_id == self.unit_id
            and unit.projection_id == "python"
            and unit.engine_id is None
            and edge.source_role == "random_number_generation"
            and edge.target.role == "data_type"
            and edge.target.name == self.module
        )

    def _governs_external(self, unit: UnitContext, edge: SourceEdge) -> bool:
        arithmetic_path = "canonical-reference/src/" + self.module.replace(".", "/") + ".py"
        selected = edge.source_role == "random_number_generation" or (
            edge.source_role == "data_type" and edge.path == arithmetic_path
        )
        return (
            unit.unit_id == self.unit_id
            and unit.projection_id == "python"
            and unit.engine_id is None
            and selected
        )

    def permits_external(self, unit: UnitContext, edge: SourceEdge) -> bool:
        """Admit pinned mpmath only in canonical RNG or the exact arithmetic leaf."""
        return self._governs_external(unit, edge) and edge.target.name == self.external_module

    def rejects_external(self, unit: UnitContext, edge: SourceEdge) -> bool:
        """Refuse every other third-party dependency within that narrow boundary."""
        return self._governs_external(unit, edge) and edge.target.name != self.external_module


def canonical_arithmetic_boundary(
    normative: Mapping[str, object],
    *,
    error_type: type[ValueError] = ValueError,
) -> CanonicalArithmeticBoundary | None:
    """Read the narrow approved projection; never reinterpret it as a whole-role edge."""
    raw = normative.get("canonical_reference_binary32_boundary")
    if raw is None:
        rows = normative.get("allowed_dependency_edges", [])
        if isinstance(rows, list) and any(
            isinstance(row, dict)
            and any(
                isinstance(item, dict)
                and str(item.get("dependency", "")).startswith("canonical_binary32_arithmetic:")
                for item in row.get("named_projection_scoped_exceptions", [])
            )
            for row in rows
        ):
            raise error_type("ARCH-001 canonical arithmetic exception has no boundary descriptor")
        return None
    if not isinstance(raw, dict) or raw != {
        "unit_id": "canonical_reference",
        "module": "kamerton_canonical.data_type.binary32",
        "external_module": "mpmath",
        "external_version": "1.3.0",
    }:
        raise error_type("ARCH-001 canonical binary32 boundary is not the closed leaf")
    rows = normative.get("allowed_dependency_edges")
    selected = (
        [
            row
            for row in rows
            if isinstance(row, dict) and row.get("owner") == "random_number_generation"
        ]
        if isinstance(rows, list)
        else []
    )
    expected = {
        "dependency": "canonical_binary32_arithmetic:" + raw["module"],
        "projection_id": "python",
        "registry_pointer": "/normative_value/canonical_reference_binary32_boundary",
    }
    if len(selected) != 1 or selected[0].get("named_projection_scoped_exceptions") != [expected]:
        raise error_type("ARCH-001 canonical arithmetic exception is not owned by its RNG row")
    return CanonicalArithmeticBoundary(**raw)
