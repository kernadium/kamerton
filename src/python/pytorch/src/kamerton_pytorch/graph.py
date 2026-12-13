"""Resident FP32 parameters and an ordinary PyTorch inference path."""

from collections.abc import Iterator, Mapping

import torch
from torch.nn import functional


def resident_graph(
    parameters: Mapping[str, torch.Tensor], block_count: int, epsilon: float, device: torch.device
) -> InferenceGraph:
    """Copy masters even on CPU: an optimizer must never mutate the caller's weights."""
    if device.type not in ("cpu", "cuda"):
        raise ValueError("PyTorch anchor requires a CPU or ROCm device")
    if device.type == "cuda" and not torch.version.hip:
        raise ValueError("the GPU anchor requires a ROCm build of PyTorch")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("the selected ROCm device is not visible to this PyTorch process")
    return InferenceGraph(
        {name: value.detach().to(device=device, copy=True) for name, value in parameters.items()},
        block_count,
        epsilon,
    )


class ResidualBlock(torch.nn.Module):
    def __init__(self, parameters: Mapping[str, torch.Tensor], prefix: str, epsilon: float) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(parameters[f"{prefix}.normalization_scale"])
        self.up = torch.nn.Parameter(parameters[f"{prefix}.up_projection.weight"])
        self.gate = torch.nn.Parameter(parameters[f"{prefix}.gate_projection.weight"])
        self.down = torch.nn.Parameter(parameters[f"{prefix}.down_projection.weight"])
        self.epsilon = epsilon

    def named_masters(self, prefix: str) -> Iterator[tuple[str, torch.nn.Parameter]]:
        yield f"{prefix}.normalization_scale", self.scale
        yield f"{prefix}.up_projection.weight", self.up
        yield f"{prefix}.gate_projection.weight", self.gate
        yield f"{prefix}.down_projection.weight", self.down

    def forward(self, residual: torch.Tensor) -> torch.Tensor:
        normalized = _normalize(residual, self.scale, self.epsilon)
        up = functional.linear(normalized, self.up)
        gate = functional.linear(normalized, self.gate)
        return residual + functional.linear(up * functional.silu(gate), self.down)


class InferenceGraph(torch.nn.Module):
    """Construct from admitted parameters; do not initialize a second set of random weights."""

    def __init__(
        self, parameters: Mapping[str, torch.Tensor], block_count: int, epsilon: float
    ) -> None:
        super().__init__()
        if any(parameter.dtype != torch.float32 for parameter in parameters.values()):
            raise ValueError("master parameters must use FP32")
        self.input_projection = torch.nn.Parameter(parameters["input_projection.weight"])
        self.blocks = torch.nn.ModuleList(
            ResidualBlock(parameters, f"blocks.{number:08d}", epsilon)
            for number in range(block_count)
        )
        self.scale = torch.nn.Parameter(parameters["final_normalization.normalization_scale"])
        self.output_projection = torch.nn.Parameter(parameters["output_projection.weight"])
        bias = parameters.get("output_projection.bias")
        self.output_bias = None if bias is None else torch.nn.Parameter(bias)
        self.epsilon = epsilon
        self.evaluation_projections = 0

    def named_masters(self) -> Iterator[tuple[str, torch.nn.Parameter]]:
        """Expose the live master and its canonical wire name, not its optimizer-list index."""
        yield "input_projection.weight", self.input_projection
        for ordinal, block in enumerate(self.blocks):
            assert isinstance(block, ResidualBlock)
            yield from block.named_masters(f"blocks.{ordinal:08d}")
        yield "final_normalization.normalization_scale", self.scale
        yield "output_projection.weight", self.output_projection
        if self.output_bias is not None:
            yield "output_projection.bias", self.output_bias

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = functional.linear(inputs, self.input_projection)
        for block in self.blocks:
            residual = block(residual)
        normalized = _normalize(residual, self.scale, self.epsilon)
        result = functional.linear(normalized, self.output_projection, self.output_bias)
        if not self.training:
            self.evaluation_projections += 1
        return result


def _normalize(residual: torch.Tensor, scale: torch.Tensor, epsilon: float) -> torch.Tensor:
    # Normalize in master precision. Autocast chooses the next linear operation's dtype.
    return functional.rms_norm(residual.to(scale.dtype), scale.shape, scale, epsilon)
