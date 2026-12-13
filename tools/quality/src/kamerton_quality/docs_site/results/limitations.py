"""Reviewed per-route time-attribution notes and PyTorch comparison scope."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from kamerton_benchmark.jsonio import load_json, require_array, require_object, require_string

CodeOwner = Literal[
    "project",
    "framework",
    "framework_packaging",
    "library",
    "mixed",
    "unknown",
]
NOT_YET_KNOWN = "not yet known"
WHERE_TIME_GOES_HEADING = "## Where the time goes"
PYTORCH_LIMITATIONS_PARAGRAPH = (
    "PyTorch ran in eager mode without torch.compile, with this benchmark's BF16 and thread "
    "settings. ROCm TunableOp was off; AdamW used its default, non-fused implementation. The "
    "harness sets KMP_AFFINITY=disabled on the PyTorch CPU and ROCm routes so the ROCm OpenMP "
    "runtime leaves the main thread's assigned CPU mask unchanged. Each result records its own "
    "thread environment. In a focused CPU linear-layer probe on this processor, oneDNN used "
    "native AVX-512 BF16 instructions. Some of our CPU routes widen operands and multiply in "
    "FP32; we did not trace every route or shape."
)
_OWNER_LABELS: dict[CodeOwner, str] = {
    "project": "our engine code",
    "framework": "framework code",
    "framework_packaging": "framework packaging",
    "library": "library code",
    "mixed": "both our engine code and framework or library code",
    "unknown": NOT_YET_KNOWN,
}
_WHITESPACE = re.compile(r"\s+")

# Reviewed measured-fact attributions keyed strictly by route_id.
REVIEWED_ROUTE_TIME_NOTES: Mapping[str, tuple[str, CodeOwner]] = {
    "julia-gpu": (
        "prebuilt library has no gfx1151 kernels, so XLA cannot autotune and uses an untuned "
        "GEMM algorithm",
        "framework_packaging",
    ),
    "rust-burn-cpu": (
        "single-threaded casts and elementwise operations in burn-flex",
        "framework",
    ),
    "cpp-kokkos": (
        "Kokkos Kernels cannot pass BF16 matrix multiplications to AMD's rocBLAS, so our engine "
        "converts them to FP32 first; rocBLAS then picks small-tile FP32 kernels on this GPU.",
        "library",
    ),
}


@dataclass(frozen=True, slots=True)
class SlowEngineLimitation:
    """One route's reviewed time attribution keyed by route_id."""

    route_id: str
    engine_id: str
    engine_name: str
    device: str
    where_time_goes: str | None
    code_owner: CodeOwner

    def __post_init__(self) -> None:
        if not self.route_id or not self.engine_id or not self.engine_name or not self.device:
            raise ValueError(
                "route time attribution requires route_id, engine_id, engine_name, and device"
            )
        if self.code_owner not in _OWNER_LABELS:
            raise ValueError(f"unknown route code_owner: {self.code_owner!r}")
        if self.where_time_goes is not None and not self.where_time_goes.strip():
            raise ValueError("where_time_goes must be non-empty or None")


def _escape_table_cell(text: str) -> str:
    return _WHITESPACE.sub(" ", text).strip().replace("|", r"\|")


def format_slow_engine_limitations_markdown(
    entries: Sequence[SlowEngineLimitation],
    *,
    include_pytorch_scope: bool = True,
) -> str:
    """Render per-route time attribution notes and the verbatim PyTorch comparison scope."""
    lines = [
        WHERE_TIME_GOES_HEADING,
        "",
        "Each note states where the time goes and whose code that is, or states that it is "
        "not yet known.",
        "",
        "| Engine | Device | Where time goes | Code ownership |",
        "| --- | --- | --- | --- |",
    ]
    for entry in entries:
        where = (
            NOT_YET_KNOWN
            if entry.where_time_goes is None
            else _escape_table_cell(entry.where_time_goes)
        )
        owner = _OWNER_LABELS[entry.code_owner]
        lines.append(
            f"| {_escape_table_cell(entry.engine_name)} | {_escape_table_cell(entry.device)} | "
            f"{where} | {owner} |"
        )
    if include_pytorch_scope:
        lines.extend(("", "### PyTorch comparison scope", "", PYTORCH_LIMITATIONS_PARAGRAPH))
    return "\n".join(lines)


def _educational_engine_ids(root: Path) -> frozenset[str]:
    path = root / "benchmarks/engine-design-reasons.json"
    if not path.is_file():
        return frozenset()
    doc = load_json(path, "engine design reasons")
    ids: set[str] = set()
    for item in require_array(doc.get("engines"), "engines"):
        entry = require_object(item, "engine design entry")
        engine_id = require_string(entry.get("engine_id"), "engine_id")
        reason = require_string(entry.get("backward_reason"), "backward_reason")
        if "teaching clarity" in reason and "scalar" in reason.casefold():
            ids.add(engine_id)
    return frozenset(ids)


def slow_engine_notes_from_design_reasons(
    root: Path,
    route_entries: Sequence[tuple[str, str, str, str]],
    *,
    explicit_notes: Mapping[str, tuple[str | None, CodeOwner]] | None = None,
    include_reviewed_defaults: bool = True,
) -> tuple[SlowEngineLimitation, ...]:
    """Build per-route time notes keyed by route_id for (route_id, engine_id, engine_name, device).

    Reviewed per-route measured-fact attributions and educational scalar engine design reasons take
    precedence; unattributed routes explicitly report 'not yet known'.
    """
    educational = _educational_engine_ids(root)
    reviewed: dict[str, tuple[str | None, CodeOwner]] = (
        dict(REVIEWED_ROUTE_TIME_NOTES) if include_reviewed_defaults else {}
    )
    if explicit_notes is not None:
        reviewed.update(explicit_notes)
    notes: list[SlowEngineLimitation] = []
    seen: set[str] = set()
    for route_id, engine_id, engine_name, device in route_entries:
        if route_id in seen:
            continue
        seen.add(route_id)
        if route_id in reviewed:
            where, owner = reviewed[route_id]
        elif engine_id in educational:
            where = "explicit scalar loops written for teaching clarity without SIMD or BLAS"
            owner = "project"
        else:
            where = None
            owner = "unknown"
        notes.append(
            SlowEngineLimitation(
                route_id=route_id,
                engine_id=engine_id,
                engine_name=engine_name,
                device=device,
                where_time_goes=where,
                code_owner=owner,
            )
        )
    return tuple(notes)


__all__ = [
    "NOT_YET_KNOWN",
    "PYTORCH_LIMITATIONS_PARAGRAPH",
    "REVIEWED_ROUTE_TIME_NOTES",
    "WHERE_TIME_GOES_HEADING",
    "CodeOwner",
    "SlowEngineLimitation",
    "format_slow_engine_limitations_markdown",
    "slow_engine_notes_from_design_reasons",
]
