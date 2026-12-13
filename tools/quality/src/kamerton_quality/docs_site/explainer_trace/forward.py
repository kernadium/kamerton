"""Forward-pass graph traversal assembling named steps in execution order."""

from __future__ import annotations

from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.engine.activation_cache import ActivationRecord

from .forward_operations import (
    AddStepSpec,
    ProjectionSpec,
    RmsNormSpec,
    add_step,
    projection_step,
    rmsnorm_step,
    swiglu_forward_step,
)
from .setup import STORY_INPUT_SOURCE, ExplainerSetup, TraceIndex, block_prefix, value_record


def _forward_entry_steps(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    base: str,
) -> list[tuple[str, JsonObject]]:
    return [
        (
            "input",
            {
                "title": "Input rows",
                "op": "input",
                "site": "input",
                "equation": "x (each row is one example)",
                "reads": ["/network/input"],
                "values": {
                    "raw_input": value_record(
                        setup.input_tensor,
                        "fp32",
                        f"{STORY_INPUT_SOURCE} (binary32)",
                        {"ref": {"kind": "story", "name": "input"}},
                    ),
                    **trace_index.store_values("input", "input"),
                },
            },
        ),
        (
            "input_projection",
            projection_step(
                setup,
                trace_index,
                mode,
                ProjectionSpec(
                    "Input projection",
                    "input_projection",
                    trace_index.stored("input"),
                    f"{base}/steps/input/values/input",
                    "input_projection.weight",
                    "residual_stream",
                ),
            ),
        ),
    ]


def _block_norm_and_projections(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    base: str,
    block_context: tuple[int, str, str, ActivationRecord],
) -> list[tuple[str, JsonObject]]:
    block_number, residual_site, residual_pointer, cached_record = block_context
    prefix = block_prefix(block_number)
    label = f"block {block_number + 1}"
    step_prefix = f"block{block_number}"
    steps: list[tuple[str, JsonObject]] = [
        (
            f"{step_prefix}.rmsnorm",
            rmsnorm_step(
                setup,
                trace_index,
                mode,
                RmsNormSpec(
                    f"RMSNorm, {label}",
                    f"{prefix}.normalized",
                    f"{prefix}.normalized",
                    residual_site,
                    residual_pointer,
                    f"{prefix}.normalization_scale",
                    cached_record.blocks[block_number].normalization.inverse_root_mean_square,
                ),
            ),
        )
    ]
    normalized = trace_index.stored(f"{prefix}.normalized")
    norm_pointer = f"{base}/steps/{step_prefix}.rmsnorm/values/normalized"
    branches = (("up_projection", "Up projection"), ("gate_projection", "Gate projection"))
    for branch, title in branches:
        steps.append(
            (
                f"{step_prefix}.{branch}",
                projection_step(
                    setup,
                    trace_index,
                    mode,
                    ProjectionSpec(
                        f"{title}, {label}",
                        f"{prefix}.{branch}",
                        normalized,
                        norm_pointer,
                        f"{prefix}.{branch}.weight",
                        branch,
                    ),
                ),
            )
        )
    return steps


def _block_swiglu_and_residual(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    base: str,
    block_context: tuple[int, str, str],
) -> tuple[list[tuple[str, JsonObject]], str, str]:
    block_number, residual_site, residual_pointer = block_context
    prefix = block_prefix(block_number)
    label = f"block {block_number + 1}"
    step_prefix = f"block{block_number}"
    up_pointer = f"{base}/steps/{step_prefix}.up_projection/values/up_projection"
    gate_pointer = f"{base}/steps/{step_prefix}.gate_projection/values/gate_projection"
    swiglu_pointer = f"{base}/steps/{step_prefix}.swiglu/values/gated_activation"
    delta_pointer = f"{base}/steps/{step_prefix}.down_projection/values/block_delta"
    next_pointer = f"{base}/steps/{step_prefix}.residual_add/values/next_residual_stream"
    steps: list[tuple[str, JsonObject]] = [
        (
            f"{step_prefix}.swiglu",
            swiglu_forward_step(trace_index, mode, prefix, label, [up_pointer, gate_pointer]),
        ),
        (
            f"{step_prefix}.down_projection",
            projection_step(
                setup,
                trace_index,
                mode,
                ProjectionSpec(
                    f"Down projection, {label}",
                    f"{prefix}.block_delta",
                    trace_index.stored(f"{prefix}.gated_activation"),
                    swiglu_pointer,
                    f"{prefix}.down_projection.weight",
                    "block_delta",
                ),
            ),
        ),
        (
            f"{step_prefix}.residual_add",
            add_step(
                trace_index,
                mode,
                AddStepSpec(
                    f"Residual add, {label}",
                    f"{prefix}.next_residual_stream",
                    residual_site,
                    "residual_stream",
                    f"{prefix}.block_delta",
                    "block_delta",
                    "next_residual_stream",
                    [residual_pointer, delta_pointer],
                    "residual_add",
                    "h' = h + delta",
                ),
            ),
        ),
    ]
    return steps, f"{prefix}.next_residual_stream", next_pointer


def _forward_head_steps(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    base: str,
    head_context: tuple[str, str, ActivationRecord],
) -> list[tuple[str, JsonObject]]:
    residual_site, residual_pointer, cached_record = head_context
    return [
        (
            "final_rmsnorm",
            rmsnorm_step(
                setup,
                trace_index,
                mode,
                RmsNormSpec(
                    "Final RMSNorm",
                    "final_normalization",
                    "final_normalization",
                    residual_site,
                    residual_pointer,
                    "final_normalization.normalization_scale",
                    cached_record.final_normalization.inverse_root_mean_square,
                ),
            ),
        ),
        (
            "output_projection",
            projection_step(
                setup,
                trace_index,
                mode,
                ProjectionSpec(
                    "Output projection",
                    "output_projection",
                    trace_index.stored("final_normalization"),
                    f"{base}/steps/final_rmsnorm/values/normalized",
                    "output_projection.weight",
                    "output",
                    "output_projection.bias",
                ),
            ),
        ),
    ]


def build_forward_steps(
    setup: ExplainerSetup,
    trace_index: TraceIndex,
    mode: NumericMode,
    base: str,
    cached_record: ActivationRecord,
) -> tuple[list[str], JsonObject]:
    """Assemble the complete forward pass in execution order as named steps."""
    entries = _forward_entry_steps(setup, trace_index, mode, base)
    residual_site = "input_projection"
    residual_pointer = f"{base}/steps/input_projection/values/residual_stream"
    for block_number in range(setup.model_configuration.block_count):
        entries.extend(
            _block_norm_and_projections(
                setup,
                trace_index,
                mode,
                base,
                (block_number, residual_site, residual_pointer, cached_record),
            )
        )
        tail_steps, residual_site, residual_pointer = _block_swiglu_and_residual(
            setup, trace_index, mode, base, (block_number, residual_site, residual_pointer)
        )
        entries.extend(tail_steps)
    entries.extend(
        _forward_head_steps(
            setup, trace_index, mode, base, (residual_site, residual_pointer, cached_record)
        )
    )
    return [step_id for step_id, _ in entries], dict(entries)
