"""Independent PyTorch graph operations with explicit activation-store boundaries."""

from collections.abc import Callable
from typing import Final, Literal, cast

import torch

type NumericMode = Literal["bf16", "fp32"]

# Contract: bfloat16 retains one implicit and seven explicit significand bits.
_BFLOAT16_SIGNIFICAND_BITS: Final = 8
# Derived: minimum normal exponent (-126) minus seven fraction bits.
_BFLOAT16_MINIMUM_QUANTUM_EXPONENT: Final = -133


def round_value(value: torch.Tensor, numeric_mode: NumericMode) -> torch.Tensor:
    """Return one value rounded to its graph storage dtype in the evaluation container."""

    storage_dtype = torch.bfloat16 if numeric_mode == "bf16" else torch.float32
    if numeric_mode == "bf16" and value.dtype == torch.float64:
        # Round once in exact power-of-two units before PyTorch's binary32-mediated cast.
        _, exponent = torch.frexp(value)
        quantum_exponent = (exponent - _BFLOAT16_SIGNIFICAND_BITS).clamp(
            min=_BFLOAT16_MINIMUM_QUANTUM_EXPONENT
        )
        units = torch.round(torch.ldexp(value, -quantum_exponent))
        value = torch.ldexp(units, quantum_exponent)
    return value.to(dtype=storage_dtype).to(dtype=value.dtype)


def forward_store(value: torch.Tensor, numeric_mode: NumericMode) -> torch.Tensor:
    """Round a forward value without inventing a backward-store boundary."""

    rounded = round_value(value, numeric_mode)
    return value + (rounded - value).detach()


def activation_store(value: torch.Tensor, numeric_mode: NumericMode) -> torch.Tensor:
    """Round a forward activation and its declared incoming activation gradient."""

    stored = forward_store(value, numeric_mode)
    if stored.requires_grad:
        cast(Callable[[Callable[[torch.Tensor], torch.Tensor]], object], stored.register_hook)(
            lambda gradient: round_value(gradient, numeric_mode)
        )
    return stored


def matrix_multiplication(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    numeric_mode: NumericMode,
) -> torch.Tensor:
    compute_input = activation_store(input_tensor, numeric_mode)
    compute_weight = forward_store(weight, numeric_mode)
    return activation_store(
        torch.matmul(compute_input, compute_weight.transpose(0, 1)), numeric_mode
    )


def dense_forward(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    numeric_mode: NumericMode,
) -> torch.Tensor:
    compute_input = activation_store(input_tensor, numeric_mode)
    compute_weight = forward_store(weight, numeric_mode)
    compute_bias = forward_store(bias, numeric_mode)
    return activation_store(
        torch.matmul(compute_input, compute_weight.transpose(0, 1)) + compute_bias.unsqueeze(0),
        numeric_mode,
    )


def swiglu_forward(
    up_projection: torch.Tensor,
    gate_projection: torch.Tensor,
    numeric_mode: NumericMode,
) -> torch.Tensor:
    return activation_store(
        up_projection * (gate_projection * torch.sigmoid(gate_projection)), numeric_mode
    )


def rms_norm(
    residual_stream: torch.Tensor,
    scale: torch.Tensor,
    rms_epsilon: float,
    numeric_mode: NumericMode,
) -> torch.Tensor:
    compute_residual = activation_store(residual_stream, numeric_mode)
    compute_scale = forward_store(scale, numeric_mode)
    mean_square = torch.mean(compute_residual * compute_residual, dim=1)
    inverse_root_mean_square = torch.rsqrt(mean_square + rms_epsilon)
    pre_round = (
        compute_residual * inverse_root_mean_square.unsqueeze(1) * compute_scale.unsqueeze(0)
    )
    return activation_store(pre_round, numeric_mode)
