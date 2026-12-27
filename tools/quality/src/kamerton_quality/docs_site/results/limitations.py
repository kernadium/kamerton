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
NOT_YET_KNOWN = "unknown"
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
# Bound strictly to the published Dec 12-13 v0.1.0 results revision; replace on remeasurement.
V010_PUBLIC_RESULTS_REVISION = "918e034a7a7c40befac2e5d6c80dd5c86dcf8087"
V010_JAX_GPU_TRAINING_PROFILE_ID = "network_2_batch16384_adamw32"
V010_PYTORCH_BF16_BATCH1_PROFILE_ID = "diagnostic_network_2_batch1_existing_2a_streams"
V010_PYTORCH_AUTOCAST_NOTE = (
    "For BF16 prediction, this run used autocast. It converted the FP32 weight matrices to "
    "BF16 on every call (50 matrices for network 2), even at batch size 1. These conversions "
    "can be done once at load time instead. We have not measured the effect on these times."
)
V010_PYTORCH_LIMITATIONS_PARAGRAPH = (
    "PyTorch ran in eager mode without torch.compile, with this benchmark's BF16 and thread "
    "settings. ROCm TunableOp was off; AdamW used its default, non-fused implementation. "
    f"{V010_PYTORCH_AUTOCAST_NOTE} "
    "The harness sets KMP_AFFINITY=disabled on the PyTorch CPU and ROCm routes so the ROCm OpenMP "
    "runtime leaves the main thread's assigned CPU mask unchanged. Each result records its own "
    "thread environment. In a focused CPU linear-layer probe on this processor, oneDNN used "
    "native AVX-512 BF16 instructions. Some of our CPU routes widen operands and multiply in "
    "FP32; we did not trace every route or shape."
)
V010_JAX_GPU_TUNING_NOTE = (
    "In this run all 315 saved compiler choices matched the first candidate. We cannot tell "
    "whether tuning found the fastest kernels. The benchmark used the host clock to time the "
    "kernels that ran."
)
V010_STORED_ROUTE_TIME_NOTES: Mapping[str, tuple[str, CodeOwner]] = {
    "python-jax-gpu": (V010_JAX_GPU_TUNING_NOTE, "unknown"),
}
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
    pytorch_scope_paragraph: str = PYTORCH_LIMITATIONS_PARAGRAPH,
) -> str:
    """Render per-route time attribution notes and the verbatim PyTorch comparison scope."""
    lines = [
        WHERE_TIME_GOES_HEADING,
        "",
        "Each note states where the time goes and whose code that is, or states that it is "
        "unknown.",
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
        lines.extend(("", "### PyTorch comparison scope", "", pytorch_scope_paragraph))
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
    precedence; unattributed routes explicitly report 'unknown'.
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


def v010_stored_result_notes(
    *,
    strict_reused_v010: bool,
    results_revision: str,
    measured_rows: Sequence[tuple[str, str, str, str]],
) -> tuple[dict[str, tuple[str | None, CodeOwner]] | None, str]:
    """Return v0.1.0 stored-result route notes and PyTorch paragraph only for the pinned run.

    Each tuple in measured_rows is (route_id, engine_id, number_type, profile_id) for rows
    with status "preview".
    """
    if not strict_reused_v010 or results_revision != V010_PUBLIC_RESULTS_REVISION:
        return None, PYTORCH_LIMITATIONS_PARAGRAPH
    has_jax_training = any(
        route_id == "python-jax-gpu" and profile_id == V010_JAX_GPU_TRAINING_PROFILE_ID
        for route_id, _engine_id, _number_type, profile_id in measured_rows
    )
    has_pytorch_bf16_batch1 = any(
        engine_id == "python_pytorch"
        and number_type == "bf16"
        and profile_id == V010_PYTORCH_BF16_BATCH1_PROFILE_ID
        for _route_id, engine_id, number_type, profile_id in measured_rows
    )
    route_notes: dict[str, tuple[str | None, CodeOwner]] | None = (
        {"python-jax-gpu": V010_STORED_ROUTE_TIME_NOTES["python-jax-gpu"]}
        if has_jax_training
        else None
    )
    pytorch_paragraph = (
        V010_PYTORCH_LIMITATIONS_PARAGRAPH
        if has_pytorch_bf16_batch1
        else PYTORCH_LIMITATIONS_PARAGRAPH
    )
    return route_notes, pytorch_paragraph


__all__ = [
    "NOT_YET_KNOWN",
    "PYTORCH_LIMITATIONS_PARAGRAPH",
    "REVIEWED_ROUTE_TIME_NOTES",
    "V010_JAX_GPU_TRAINING_PROFILE_ID",
    "V010_JAX_GPU_TUNING_NOTE",
    "V010_PUBLIC_RESULTS_REVISION",
    "V010_PYTORCH_AUTOCAST_NOTE",
    "V010_PYTORCH_BF16_BATCH1_PROFILE_ID",
    "V010_PYTORCH_LIMITATIONS_PARAGRAPH",
    "V010_STORED_ROUTE_TIME_NOTES",
    "WHERE_TIME_GOES_HEADING",
    "CodeOwner",
    "SlowEngineLimitation",
    "format_slow_engine_limitations_markdown",
    "slow_engine_notes_from_design_reasons",
    "v010_stored_result_notes",
]
