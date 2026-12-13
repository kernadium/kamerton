"""Load the graph and inputs once, then run ordinary forward passes on the selected device."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import torch
from kamerton_python_shared.graph.forward_sequence import (
    ForwardExecutionCallbacks,
    PreparedForwardRanges,
)

from .graph import InferenceGraph, resident_graph


@dataclass(frozen=True, slots=True, kw_only=True)
class ForwardExecution:
    numeric_mode: Literal["fp32", "bf16"]
    device: torch.device
    forward_limit: int
    session: bool = False


def prepare_forward(
    parameters: Mapping[str, torch.Tensor],
    inputs: tuple[torch.Tensor, ...],
    *,
    block_count: int,
    rms_epsilon: float,
    execution: ForwardExecution,
) -> PreparedForwardRanges[torch.Tensor, torch.Tensor]:
    """Own a private graph and resident inputs until the returned operation closes."""
    device = execution.device
    if execution.numeric_mode not in ("fp32", "bf16"):
        raise ValueError("PyTorch inference requires fp32 or bf16")
    graph: InferenceGraph | None = resident_graph(
        parameters, block_count, rms_epsilon, device
    ).eval()
    resident_inputs = tuple(value.detach().to(device=device, copy=True) for value in inputs)
    completed = 0

    def predict(value: torch.Tensor, ordinal: int) -> torch.Tensor:
        nonlocal completed
        if graph is None or ordinal != completed:
            raise RuntimeError("forward called outside the active PyTorch sequence")
        with (
            torch.inference_mode(),
            torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=execution.numeric_mode == "bf16"
            ),
        ):
            output: torch.Tensor = graph(value)
        if graph.evaluation_projections != ordinal + 1:
            raise RuntimeError("resident forward returned without its next output projection")
        if device.type == "cuda":
            torch.cuda.current_stream(device).synchronize()
        completed = graph.evaluation_projections
        return output

    def release() -> None:
        nonlocal graph
        graph = None

    return PreparedForwardRanges(
        resident_inputs,
        execution.forward_limit,
        ForwardExecutionCallbacks(
            predict=predict, completed_count=lambda: completed, release=release
        ),
        session=execution.session,
    )
