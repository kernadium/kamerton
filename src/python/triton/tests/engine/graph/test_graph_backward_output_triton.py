"""Given/When/Then physical-device proof for graph output-head backward."""

from __future__ import annotations

import pytest
import torch
from kamerton_python_shared.graph.records import (
    OutputHeadBackwardRecord,
)
from kamerton_python_test_support.graph_operations import trace_operations

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView, TensorViewClass
from kamerton_triton.engine import forward, initialize
from kamerton_triton.engine.backward import (
    _backward_output_head,
)
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.engine.graph.graph_forward_test_support import (
    admitted_graph_configuration,
    graph_input,
)
from tests.random_number_generation.initialization_authority_test_support import (
    initialization_configuration,
    initialization_input,
)
from tests.random_number_generation.parameter_initialization_test_support import (
    require_gpu_anchor,
    torch_engine_device,
)

pytestmark = pytest.mark.rocm


def _trace_projection_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls = trace_operations(monkeypatch, kernels, ("dense_backward", "matrix_multiplication"))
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


def _output_gradient(device: torch.device) -> tuple[torch.Tensor, TensorView]:
    storage = torch.tensor(
        ((0.75, -1.25), (2.0, 0.5)),
        dtype=torch.float32,
        device=device,
    )
    tensor = storage.transpose(0, 1)
    view = torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform((1, 0), (1, 1)),
    )
    return tensor, view


def _assert_gradient_values(
    result: OutputHeadBackwardRecord[TensorView],
    expected_normalized: torch.Tensor,
    expected_weight: torch.Tensor,
    expected_bias: torch.Tensor,
    *,
    output_bias: bool,
) -> None:
    torch.testing.assert_close(
        torch_backend.logical_tensor(result.normalized_gradient),
        expected_normalized,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    torch.testing.assert_close(
        torch_backend.logical_tensor(result.weight_gradient),
        expected_weight,
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    if not output_bias:
        assert result.bias_gradient is None
        return
    assert result.bias_gradient is not None
    torch.testing.assert_close(
        torch_backend.logical_tensor(result.bias_gradient),
        expected_bias,
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def _assert_fresh_contiguous(
    result: OutputHeadBackwardRecord[TensorView],
    borrowed: tuple[TensorView, TensorView, TensorView],
) -> None:
    outputs = (
        result.normalized_gradient,
        result.weight_gradient,
        *((result.bias_gradient,) if result.bias_gradient is not None else ()),
    )
    assert all(
        output.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR for output in outputs
    )
    identities = {
        *(view.descriptor.storage_identity for view in borrowed),
        *(output.descriptor.storage_identity for output in outputs),
    }
    assert len(identities) == len(borrowed) + len(outputs)


class WhenGraphOutputHeadBackwardRunsOnGpu:
    @pytest.mark.parametrize("output_bias", (False, True), ids=("biasless", "biased"))
    def should_match_independent_torch_and_leave_the_partial_cache_unconsumed(
        self,
        output_bias: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one complete forward cache and an independent noncontiguous output gradient
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(output_bias=output_bias)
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
            batch_identity="batch_backward_output",
        )
        final_normalized = forward_result.activation_cache.final_normalization.normalized
        output_weight = registry["output_projection.weight"].tensor_view
        output_gradient_tensor, output_gradient = _output_gradient(device)
        normalized_tensor = torch_backend.logical_tensor(final_normalized)
        weight_tensor = torch_backend.logical_tensor(output_weight)
        expected_normalized = output_gradient_tensor @ weight_tensor
        expected_weight = output_gradient_tensor.transpose(0, 1) @ normalized_tensor
        expected_bias = torch.sum(output_gradient_tensor, dim=0)
        calls = _trace_projection_operations(monkeypatch)

        # When: the bounded graph-backward slice reverses only the output projection
        result = _backward_output_head(
            configuration.model_configuration,
            registry,
            forward_result.activation_cache,
            output_gradient,
        )

        # Then: the configured route, exact gradients, ownership, and cache authority remain intact
        expected_calls = (
            ("dense_backward",)
            if output_bias
            else ("matrix_multiplication", "_weight_gradient_product")
        )
        assert tuple(calls) == expected_calls
        _assert_gradient_values(
            result,
            expected_normalized,
            expected_weight,
            expected_bias,
            output_bias=output_bias,
        )
        _assert_fresh_contiguous(
            result,
            (final_normalized, output_weight, output_gradient),
        )
        scope = KernelExecutionScope(
            "batch_backward_output",
            registry.parameter_generation_id,
        )
        assert (
            require_activation_cache(
                forward_result.activation_cache,
                configuration.configuration_sha256,
                scope,
                registry,
            )
            is forward_result.activation_cache
        )
