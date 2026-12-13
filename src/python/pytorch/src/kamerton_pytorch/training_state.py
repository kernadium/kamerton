"""Snapshot updated FP32 weights for inference, not optimizer continuation."""

import torch
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

from .graph import InferenceGraph


def snapshot_master(name: str, value: torch.Tensor) -> TensorRecord:
    if value.dtype != torch.float32:
        raise ValueError(f"native master {name} is not FP32")
    host = value.detach().to("cpu").contiguous()
    if not bool(torch.isfinite(host).all()):
        raise FloatingPointError(f"native tensor {name} is not finite")
    return TensorRecord(
        name=name, dtype=TensorDType.FP32, shape=tuple(value.shape), payload=host.numpy().tobytes()
    )


def capture_master_weights(
    graph: InferenceGraph, optimizer: torch.optim.AdamW, completed_steps: int
) -> tuple[TensorRecord, ...]:
    """Optimizer moments stay on their device and are not part of a comparison result."""
    if completed_steps < 1:
        raise ValueError("native training result requires a completed step")
    masters: list[TensorRecord] = []
    for name, parameter in graph.named_masters():
        state = optimizer.state.get(parameter)
        if state is None or state["step"].item() != completed_steps:
            raise ValueError(f"native AdamW step counter differs for {name}")
        masters.append(snapshot_master(name, parameter))
    return tuple(masters)
