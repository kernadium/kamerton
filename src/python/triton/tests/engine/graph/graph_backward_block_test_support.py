"""Independent equations and assertions for graph block-backward tests."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from kamerton_python_shared.graph.records import (
    BlockBackwardRecord,
    BlocksBackwardRecord,
)

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.engine import ActivationCache, BlockActivationCacheEntry, ParameterRegistry
from kamerton_triton.kernels import RmsNormForwardCache
from tests.kernels.rms_norm.rms_norm_test_support import assert_within_fp32_engine_envelope


@dataclass(frozen=True, slots=True)
class ExpectedBlockGradients:
    """Independent stored gradients for one numbered residual block."""

    block_number: int
    residual_gradient: torch.Tensor
    normalization_scale_gradient: torch.Tensor
    up_projection_weight_gradient: torch.Tensor
    gate_projection_weight_gradient: torch.Tensor
    down_projection_weight_gradient: torch.Tensor


def _stored(value: torch.Tensor) -> torch.Tensor:
    return value.to(torch.float32).to(torch.float64)


def _tensor(view: TensorView) -> torch.Tensor:
    return torch_backend.logical_tensor(view).to(torch.float64)


def _parameter(registry: ParameterRegistry, name: str) -> torch.Tensor:
    return _tensor(registry[name].tensor_view)


def _matrix_backward(
    input_tensor: torch.Tensor,
    weight: torch.Tensor,
    result_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        _stored(result_gradient @ weight),
        _stored(result_gradient.transpose(0, 1) @ input_tensor),
    )


def _rms_backward(
    cache: RmsNormForwardCache,
    result_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = _tensor(cache.residual_stream)
    scale = _tensor(cache.normalization_scale)
    inverse = _tensor(cache.inverse_root_mean_square)[:, None]
    scaled_gradient = result_gradient * scale
    projection = torch.sum(scaled_gradient * residual, dim=1, keepdim=True) / residual.shape[1]
    input_gradient = _stored(
        scaled_gradient * inverse - residual * (inverse**3) * projection,
    )
    scale_gradient = _stored(torch.sum(result_gradient * residual * inverse, dim=0))
    return input_gradient, scale_gradient


def _expected_block(
    registry: ParameterRegistry,
    block: BlockActivationCacheEntry,
    next_residual_gradient: torch.Tensor,
) -> ExpectedBlockGradients:
    prefix = f"blocks.{block.block_number:08d}."
    gated_gradient, down_weight_gradient = _matrix_backward(
        _tensor(block.gated_activation),
        _parameter(registry, prefix + "down_projection.weight"),
        next_residual_gradient,
    )
    up_projection = _tensor(block.up_projection)
    gate_projection = _tensor(block.gate_projection)
    sigmoid_gate = torch.sigmoid(gate_projection)
    up_gradient = _stored(gated_gradient * (gate_projection * sigmoid_gate))
    silu_derivative = sigmoid_gate + (gate_projection * sigmoid_gate) * (1.0 - sigmoid_gate)
    gate_gradient = _stored(gated_gradient * up_projection * silu_derivative)
    up_input, up_weight = _matrix_backward(
        _tensor(block.normalized),
        _parameter(registry, prefix + "up_projection.weight"),
        up_gradient,
    )
    gate_input, gate_weight = _matrix_backward(
        _tensor(block.normalized),
        _parameter(registry, prefix + "gate_projection.weight"),
        gate_gradient,
    )
    normalized_gradient = _stored(up_input + gate_input)
    normalization_input, normalization_scale = _rms_backward(
        block.normalization,
        normalized_gradient,
    )
    residual_gradient = _stored(next_residual_gradient + normalization_input)
    return ExpectedBlockGradients(
        block.block_number,
        residual_gradient,
        normalization_scale,
        up_weight,
        gate_weight,
        down_weight_gradient,
    )


def expected_blocks(
    registry: ParameterRegistry,
    activation_cache: ActivationCache,
    upstream: TensorView,
) -> tuple[torch.Tensor, tuple[ExpectedBlockGradients, ...]]:
    """Evaluate independent fp64 equations with each declared fp32 store."""

    residual_gradient = _tensor(upstream)
    reverse_results: list[ExpectedBlockGradients] = []
    for block in reversed(activation_cache.blocks):
        result = _expected_block(registry, block, residual_gradient)
        reverse_results.append(result)
        residual_gradient = result.residual_gradient
    return residual_gradient, tuple(reversed(reverse_results))


def assert_expected_blocks(
    result: BlocksBackwardRecord[TensorView, BlockBackwardRecord[TensorView]],
    expected_residual: torch.Tensor,
    expected_blocks_by_number: tuple[ExpectedBlockGradients, ...],
    reduction_extent: int,
) -> None:
    """Compare every published block gradient with a shape-derived fp32 envelope."""

    actual_blocks = result.blocks
    assert tuple(block.block_number for block in actual_blocks) == tuple(
        block.block_number for block in expected_blocks_by_number
    )
    pairs: list[tuple[TensorView, torch.Tensor]] = [
        (result.residual_gradient, expected_residual),
    ]
    for actual_block, expected_block in zip(
        actual_blocks,
        expected_blocks_by_number,
        strict=True,
    ):
        pairs.extend(
            (
                (actual_block.residual_gradient, expected_block.residual_gradient),
                (
                    actual_block.normalization_scale_gradient,
                    expected_block.normalization_scale_gradient,
                ),
                (
                    actual_block.up_projection_weight_gradient,
                    expected_block.up_projection_weight_gradient,
                ),
                (
                    actual_block.gate_projection_weight_gradient,
                    expected_block.gate_projection_weight_gradient,
                ),
                (
                    actual_block.down_projection_weight_gradient,
                    expected_block.down_projection_weight_gradient,
                ),
            ),
        )
    for actual_view, expected_tensor in pairs:
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(actual_view),
            expected_tensor.detach().cpu().numpy(),
            reduction_extent,
        )


def assert_fresh_block_outputs(
    result: BlocksBackwardRecord[TensorView, BlockBackwardRecord[TensorView]], upstream: TensorView
) -> None:
    """Require fresh contiguous stores without double-counting the final residual alias."""

    outputs = tuple(
        output
        for block in result.blocks
        for output in (
            block.residual_gradient,
            block.normalization_scale_gradient,
            block.up_projection_weight_gradient,
            block.gate_projection_weight_gradient,
            block.down_projection_weight_gradient,
        )
    )
    assert result.residual_gradient is result.blocks[0].residual_gradient
    assert all(
        output.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR for output in outputs
    )
    identities = [output.descriptor.storage_identity for output in outputs]
    assert len(set(identities)) == len(identities)
    assert upstream.descriptor.storage_identity not in identities
