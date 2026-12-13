"""Reverse-mode backward graph traversal assembling named steps in stage order."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_benchmark.jsonio import JsonObject
from kamerton_canonical.data_type import NumericMode
from kamerton_canonical.engine.activation_cache import ActivationRecord

from .backward_operations import (
    MatrixBackwardSpec,
    RmsNormBackwardSpec,
    SwiGluBackwardSpec,
    loss_step,
    matrix_backward_step,
    rmsnorm_backward_step,
    swiglu_backward_step,
)
from .forward_operations import AddStepSpec, add_step
from .setup import ExplainerSetup, TraceIndex, block_prefix

__all__ = ["BackwardContext", "build_backward_steps", "loss_step"]


@dataclass(frozen=True)
class BackwardContext:
    """Shared context for assembling backward-pass steps."""

    setup: ExplainerSetup
    backward_index: TraceIndex
    forward_index: TraceIndex
    mode: NumericMode
    base: str
    forward_base: str
    cached_record: ActivationRecord


def _block_backward_mlp(
    context: BackwardContext,
    block_number: int,
    residual_gradient_site: str,
    residual_gradient_pointer: str,
) -> list[tuple[str, JsonObject]]:
    prefix = block_prefix(block_number)
    label = f"block {block_number + 1}"
    step_prefix = f"block{block_number}"
    steps: list[tuple[str, JsonObject]] = [
        (
            f"{step_prefix}.down_projection",
            matrix_backward_step(
                context.setup,
                context.backward_index,
                context.forward_index,
                context.mode,
                MatrixBackwardSpec(
                    f"Down projection backward, {label}",
                    f"{prefix}.down_projection",
                    residual_gradient_site,
                    residual_gradient_pointer,
                    f"{prefix}.gated_activation",
                    f"{context.forward_base}/steps/{step_prefix}.swiglu/values/gated_activation",
                    f"{prefix}.down_projection.weight",
                ),
            ),
        ),
        (
            f"{step_prefix}.swiglu",
            swiglu_backward_step(
                context.backward_index,
                context.forward_index,
                context.mode,
                SwiGluBackwardSpec(
                    prefix,
                    label,
                    f"{context.base}/steps/{step_prefix}.down_projection/values/input_gradient",
                    context.forward_base,
                    step_prefix,
                ),
            ),
        ),
    ]
    norm_pointer = f"{context.forward_base}/steps/{step_prefix}.rmsnorm/values/normalized"
    branches = (("up_projection", "up_gradient"), ("gate_projection", "gate_gradient"))
    for branch, gradient_name in branches:
        steps.append(
            (
                f"{step_prefix}.{branch}",
                matrix_backward_step(
                    context.setup,
                    context.backward_index,
                    context.forward_index,
                    context.mode,
                    MatrixBackwardSpec(
                        f"{branch.replace('_', ' ').capitalize()} backward, {label}",
                        f"{prefix}.{branch}",
                        f"{prefix}.{gradient_name}",
                        f"{context.base}/steps/{step_prefix}.swiglu/values/{gradient_name}",
                        f"{prefix}.normalized",
                        norm_pointer,
                        f"{prefix}.{branch}.weight",
                    ),
                ),
            )
        )
    return steps


def _block_residual_gradient_step(
    context: BackwardContext,
    prefix: str,
    label: str,
    residual_gradient_site: str,
    reads: list[str],
) -> JsonObject:
    return add_step(
        context.backward_index,
        context.mode,
        AddStepSpec(
            f"Skip path meets block path, {label}",
            f"{prefix}.residual_gradient",
            residual_gradient_site,
            "through_skip",
            f"{prefix}.normalization.input_gradient",
            "through_block",
            "residual_gradient",
            reads,
            "gradient_add",
            "dh = dh' (skip path) + dh through the block",
        ),
    )


def _block_backward_norm_and_add(
    context: BackwardContext,
    block_number: int,
    residual_gradient_site: str,
    residual_gradient_pointer: str,
) -> tuple[list[tuple[str, JsonObject]], str, str]:
    prefix = block_prefix(block_number)
    label = f"block {block_number + 1}"
    step_prefix = f"block{block_number}"
    up_grad = f"{context.base}/steps/{step_prefix}.up_projection/values/input_gradient"
    gate_grad = f"{context.base}/steps/{step_prefix}.gate_projection/values/input_gradient"
    norm_grad = f"{context.base}/steps/{step_prefix}.normalized_gradient/values/normalized_gradient"
    rms_grad = f"{context.base}/steps/{step_prefix}.rmsnorm/values/input_gradient"
    previous_step = f"block{block_number - 1}.residual_add"
    residual_site = (
        "input_projection"
        if block_number == 0
        else f"{block_prefix(block_number - 1)}.next_residual_stream"
    )
    residual_pointer = (
        f"{context.forward_base}/steps/input_projection/values/residual_stream"
        if block_number == 0
        else f"{context.forward_base}/steps/{previous_step}/values/next_residual_stream"
    )
    normalized_add = add_step(
        context.backward_index,
        context.mode,
        AddStepSpec(
            f"Gradients meet at the normalized input, {label}",
            f"{prefix}.normalized_gradient",
            f"{prefix}.up_projection.input_gradient",
            "from_up_projection",
            f"{prefix}.gate_projection.input_gradient",
            "from_gate_projection",
            "normalized_gradient",
            [up_grad, gate_grad],
            "gradient_add",
            "dn = dn_from_up + dn_from_gate",
        ),
    )
    rmsnorm_step_obj = rmsnorm_backward_step(
        context.setup,
        context.backward_index,
        context.forward_index,
        context.mode,
        RmsNormBackwardSpec(
            f"RMSNorm backward, {label}",
            f"{prefix}.normalization",
            f"{prefix}.normalized_gradient",
            norm_grad,
            residual_site,
            residual_pointer,
            f"{prefix}.normalization_scale",
            context.cached_record.blocks[block_number].normalization.inverse_root_mean_square,
            prefix,
        ),
    )
    residual_add = _block_residual_gradient_step(
        context, prefix, label, residual_gradient_site, [residual_gradient_pointer, rms_grad]
    )
    steps: list[tuple[str, JsonObject]] = [
        (f"{step_prefix}.normalized_gradient", normalized_add),
        (f"{step_prefix}.rmsnorm", rmsnorm_step_obj),
        (f"{step_prefix}.residual_gradient", residual_add),
    ]
    return (
        steps,
        f"{prefix}.residual_gradient",
        f"{context.base}/steps/{step_prefix}.residual_gradient/values/residual_gradient",
    )


def _backward_head_steps(context: BackwardContext) -> list[tuple[str, JsonObject]]:
    configuration = context.setup.model_configuration
    last_block = configuration.block_count - 1
    last_step = f"block{last_block}.residual_add"
    return [
        (
            "output_projection",
            matrix_backward_step(
                context.setup,
                context.backward_index,
                context.forward_index,
                context.mode,
                MatrixBackwardSpec(
                    "Output projection backward",
                    "output_projection",
                    "output_gradient",
                    f"{context.base.rsplit('/', 1)[0]}/loss/values/output_gradient",
                    "final_normalization",
                    f"{context.forward_base}/steps/final_rmsnorm/values/normalized",
                    "output_projection.weight",
                    configuration.output_bias,
                ),
            ),
        ),
        (
            "final_rmsnorm",
            rmsnorm_backward_step(
                context.setup,
                context.backward_index,
                context.forward_index,
                context.mode,
                RmsNormBackwardSpec(
                    "Final RMSNorm backward",
                    "final_normalization",
                    "output_projection.input_gradient",
                    f"{context.base}/steps/output_projection/values/input_gradient",
                    f"{block_prefix(last_block)}.next_residual_stream",
                    f"{context.forward_base}/steps/{last_step}/values/next_residual_stream",
                    "final_normalization.normalization_scale",
                    context.cached_record.final_normalization.inverse_root_mean_square,
                    "final_normalization",
                ),
            ),
        ),
    ]


def build_backward_steps(context: BackwardContext) -> tuple[list[str], JsonObject]:
    """Assemble the complete backward pass in reverse-mode stage order."""
    entries = _backward_head_steps(context)
    residual_gradient_site = "final_normalization.input_gradient"
    residual_gradient_pointer = f"{context.base}/steps/final_rmsnorm/values/input_gradient"
    for block_number in reversed(range(context.setup.model_configuration.block_count)):
        entries.extend(
            _block_backward_mlp(
                context, block_number, residual_gradient_site, residual_gradient_pointer
            )
        )
        norm_steps, residual_gradient_site, residual_gradient_pointer = (
            _block_backward_norm_and_add(
                context, block_number, residual_gradient_site, residual_gradient_pointer
            )
        )
        entries.extend(norm_steps)
    entries.append(
        (
            "input_projection",
            matrix_backward_step(
                context.setup,
                context.backward_index,
                context.forward_index,
                context.mode,
                MatrixBackwardSpec(
                    "Input projection backward",
                    "input_projection",
                    residual_gradient_site,
                    residual_gradient_pointer,
                    "input",
                    f"{context.forward_base}/steps/input/values/input",
                    "input_projection.weight",
                ),
            ),
        )
    )
    return [step_id for step_id, _ in entries], dict(entries)
