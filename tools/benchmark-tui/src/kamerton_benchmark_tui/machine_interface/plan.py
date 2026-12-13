"""The `plan --json` preview shown before a job is appended."""

from __future__ import annotations

from dataclasses import dataclass

from .fields import Fields


@dataclass(frozen=True)
class PlanCell:
    cell_id: str
    engine_id: str
    backend_id: str
    profile_id: str
    operation: str
    estimated_memory_bytes: int


@dataclass(frozen=True)
class PlanPreview:
    plan_id: str
    plan_sha256: str
    cells: tuple[PlanCell, ...]


def read_plan(data: Fields) -> PlanPreview:
    data.constant("kind", "plan")
    return PlanPreview(
        plan_id=data.text("plan_id"),
        plan_sha256=data.text("plan_sha256"),
        cells=tuple(
            PlanCell(
                cell_id=cell.text("cell_id"),
                engine_id=cell.text("engine_id"),
                backend_id=cell.text("backend_id"),
                profile_id=cell.text("profile_id"),
                operation=cell.text("operation"),
                estimated_memory_bytes=cell.integer("estimated_memory_bytes"),
            )
            for cell in data.children("cells")
        ),
    )
