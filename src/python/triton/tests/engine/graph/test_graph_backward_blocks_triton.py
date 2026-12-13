"""Given/When/Then physical proof for private all-block reverse composition."""

from __future__ import annotations

import pytest
import torch
from kamerton_python_shared.graph.records import (
    FinalNormalizationBackwardRecord,
)
from kamerton_python_test_support.graph_operations import trace_operations

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import forward, initialize
from kamerton_triton.engine.backward import (
    _backward_blocks,
)
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import KernelError, KernelErrorCode, KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.engine.graph.graph_backward_block_test_support import (
    assert_expected_blocks,
    assert_fresh_block_outputs,
    expected_blocks,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration, graph_input
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm

_BLOCK_OPERATIONS = (
    "residual_backward",
    "matrix_multiplication",
    "_weight_gradient_product",
    "swiglu_backward",
    "matrix_multiplication",
    "_weight_gradient_product",
    "matrix_multiplication",
    "_weight_gradient_product",
    "residual_forward",
    "rms_norm_backward",
    "residual_forward",
)


def _trace_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    public_operations = set(_BLOCK_OPERATIONS) - {"_weight_gradient_product"}
    calls = trace_operations(monkeypatch, kernels, (*public_operations, "dense_backward"))
    original = dense_kernels._weight_gradient_product

    def traced(
        input_view: TensorView,
        result_gradient: TensorView,
        *,
        _finite_phase: NonfinitePhase | None = None,
    ) -> WeightGradientProductResult:
        calls.append("_weight_gradient_product")
        return original(input_view, result_gradient, _finite_phase=_finite_phase)

    monkeypatch.setattr(dense_kernels, "_weight_gradient_product", traced)
    return calls


def _upstream(device: torch.device) -> FinalNormalizationBackwardRecord[TensorView]:
    storage = torch.tensor(
        ((0.75, -1.25), (2.0, 0.5), (-0.625, 1.5), (0.25, -2.25)),
        dtype=torch.float32,
        device=device,
    )
    gradient = storage.transpose(0, 1)
    gradient_view = torch_backend.admit_tensor(
        gradient,
        NormalizedLayoutTransform((1, 0), (1, 1)),
    )
    scale_view = torch_backend.admit_contiguous_tensor(
        torch.zeros(4, dtype=torch.float32, device=device),
    )
    return FinalNormalizationBackwardRecord(gradient_view, scale_view)


class WhenAllGraphBlocksRunBackwardOnGpu:
    def should_match_independent_equations_and_preserve_outer_cache_authority(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authenticated two-block cache and noncontiguous final RMS gradient
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        device = torch_backend.logical_tensor(anchor).device
        _, input_view = graph_input(device)
        forward_result = forward(
            configuration,
            registry,
            input_view,
            batch_identity="batch_backward_blocks",
        )
        final_normalization = _upstream(device)
        expected_residual, expected_blocks_by_number = expected_blocks(
            registry,
            forward_result.activation_cache,
            final_normalization.residual_gradient,
        )
        calls = _trace_operations(monkeypatch)

        # When: every block executes through its private reverse boundary
        result = _backward_blocks(
            registry,
            forward_result.activation_cache,
            final_normalization,
        )

        # Then: reverse order, equations, ownership, replay, and outer authority are exact
        assert tuple(calls) == _BLOCK_OPERATIONS * len(forward_result.activation_cache.blocks)
        model = configuration.model_configuration
        reduction_extent = model.model_width * model.intermediate_width * model.block_count
        assert_expected_blocks(
            result,
            expected_residual,
            expected_blocks_by_number,
            reduction_extent,
        )
        assert_fresh_block_outputs(result, final_normalization.residual_gradient)
        with pytest.raises(KernelError) as replay:
            _backward_blocks(
                registry,
                forward_result.activation_cache,
                final_normalization,
            )
        assert replay.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
        scope = KernelExecutionScope("batch_backward_blocks", registry.parameter_generation_id)
        assert (
            require_activation_cache(
                forward_result.activation_cache,
                configuration.configuration_sha256,
                scope,
                registry,
            )
            is forward_result.activation_cache
        )

    def should_store_the_direct_gated_branch_gradient_only_once(self) -> None:
        # Given: exact bf16 operands that distinguish direct graph storage from an early store
        anchor = require_gpu_anchor()
        device = torch_backend.logical_tensor(anchor).device
        transform = NormalizedLayoutTransform.identity(2)
        gate = torch_backend.admit_tensor(
            torch.tensor(((-4.0,),), dtype=torch.bfloat16, device=device),
            transform,
        )
        up = torch_backend.admit_tensor(
            torch.tensor(((-3.9375,),), dtype=torch.bfloat16, device=device),
            transform,
        )
        gradient = torch_backend.admit_tensor(
            torch.tensor(((-3.6875,),), dtype=torch.bfloat16, device=device),
            transform,
        )
        scope = KernelExecutionScope("gated_branch_store", "7" * 64)
        swiglu = kernels.swiglu_forward(up, gate, scope)

        # When: the public compound operation reverses the complete gated branch
        result = kernels.swiglu_backward(swiglu.cache, gradient, scope)

        # Then: upstream*up*SiLU'(gate) receives one final bf16 store, never an early one
        observed = torch_backend.logical_tensor(result.gate_gradient)
        assert observed.item() == -0.765625
        assert observed.view(torch.uint16).item() == 0xBF44
        assert observed.view(torch.uint16).item() != 0xBF43
        with pytest.raises(KernelError) as replay:
            kernels.swiglu_backward(swiglu.cache, gradient, scope)
        assert replay.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
