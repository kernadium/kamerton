"""Native autograd and AdamW on the same resident graph used for inference."""

from typing import Literal

import torch
from kamerton_canonical.configuration import OptimizerConfiguration
from torch.nn import functional

from .graph import InferenceGraph


def native_adamw(graph: InferenceGraph, configuration: OptimizerConfiguration) -> torch.optim.AdamW:
    """Decay every master except the output bias; PyTorch owns the update and moments."""
    if configuration.optimizer_variant != "adamw32":
        raise ValueError(f"{configuration.optimizer_variant} is not native PyTorch AdamW 32")
    decay = [parameter for parameter in graph.parameters() if parameter is not graph.output_bias]
    groups = [{"params": decay, "weight_decay": configuration.weight_decay}]
    if graph.output_bias is not None:
        groups.append({"params": [graph.output_bias], "weight_decay": 0.0})
    return torch.optim.AdamW(
        groups,
        lr=configuration.learning_rate,
        betas=(configuration.beta_one, configuration.beta_two),
        eps=configuration.optimizer_epsilon,
    )


def train_batch(
    graph: InferenceGraph,
    optimizer: torch.optim.AdamW,
    batch: tuple[torch.Tensor, torch.Tensor],
    *,
    loss_identity: Literal["mean_squared_error", "softmax_cross_entropy"],
    numeric_mode: Literal["fp32", "bf16"],
) -> torch.Tensor:
    """Advance the private resident model once and return its detached pre-update loss."""
    inputs, targets = batch
    if numeric_mode not in ("fp32", "bf16"):
        raise ValueError("native PyTorch training requires fp32 or bf16")
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(inputs.device.type, dtype=torch.bfloat16, enabled=numeric_mode == "bf16"):
        predictions = graph(inputs)
        if loss_identity == "mean_squared_error":
            if predictions.shape != targets.shape or targets.dtype != torch.float32:
                raise ValueError("mean squared error requires matching FP32 targets")
            loss = functional.mse_loss(predictions.float(), targets)
        elif loss_identity == "softmax_cross_entropy":
            if targets.shape != predictions.shape[:1] or targets.dtype != torch.int64:
                raise ValueError("cross entropy requires one integer class index per sample")
            loss = functional.cross_entropy(predictions.float(), targets)
        else:
            raise ValueError("unsupported native PyTorch training loss")
    torch.autograd.backward(loss)
    optimizer.step()
    return loss.detach()
