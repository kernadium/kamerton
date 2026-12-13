"""Given/When/Then physical proof for graph input-projection backward."""

from __future__ import annotations

import pytest
import torch
from kamerton_python_shared.graph.records import (
    InputProjectionBackwardRecord,
)
from kamerton_python_test_support.graph_operations import trace_operations

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.engine import forward, initialize
from kamerton_triton.engine.backward import (
    _backward_blocks,
    _backward_final_normalization,
    _backward_input_projection,
    _backward_output_head,
)
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import KernelExecutionScope
from kamerton_triton.kernels._nonfinite import NonfinitePhase
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration, graph_input
from tests.kernels.rms_norm.rms_norm_test_support import assert_within_fp32_engine_envelope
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
    calls = trace_operations(monkeypatch, kernels, ("matrix_multiplication", "dense_backward"))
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


def _expected(
    residual_gradient: TensorView,
    input_tensor: TensorView,
    weight: TensorView,
) -> tuple[torch.Tensor, torch.Tensor]:
    gradient = torch_backend.logical_tensor(residual_gradient).to(torch.float64)
    graph_input_tensor = torch_backend.logical_tensor(input_tensor).to(torch.float64)
    weight_tensor = torch_backend.logical_tensor(weight).to(torch.float64)
    return (
        gradient @ weight_tensor,
        gradient.transpose(0, 1) @ graph_input_tensor,
    )


def _assert_fresh_contiguous(
    result: InputProjectionBackwardRecord[TensorView],
    borrowed: tuple[TensorView, ...],
) -> None:
    outputs = (result.input_gradient, result.weight_gradient)
    assert all(
        output.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR for output in outputs
    )
    identities = {
        *(view.descriptor.storage_identity for view in borrowed),
        *(output.descriptor.storage_identity for output in outputs),
    }
    assert len(identities) == len(borrowed) + len(outputs)


class WhenGraphInputProjectionBackwardRunsOnGpu:
    def should_match_independent_torch_and_preserve_outer_cache_authority(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an authenticated graph reverse path through every retained residual block
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration()
        registry = initialize(
            initialization_configuration(configuration),
            torch_engine_device(anchor),
            initialization_input=initialization_input(),
        )
        _, input_view = graph_input(torch_backend.logical_tensor(anchor).device)
        forward_result = forward(
            configuration,
            registry,
            input_view,
            batch_identity="batch_backward_input_projection",
        )
        output_head = _backward_output_head(
            configuration.model_configuration,
            registry,
            forward_result.activation_cache,
            forward_result.output,
        )
        final_normalization = _backward_final_normalization(
            forward_result.activation_cache,
            output_head,
        )
        blocks = _backward_blocks(
            registry,
            forward_result.activation_cache,
            final_normalization,
        )
        input_tensor = forward_result.activation_cache.input_tensor
        weight = registry["input_projection.weight"].tensor_view
        expected_input, expected_weight = _expected(
            blocks.residual_gradient,
            input_tensor,
            weight,
        )
        calls = _trace_projection_operations(monkeypatch)

        # When: the final private projection boundary consumes the all-block gradient
        result = _backward_input_projection(
            registry,
            forward_result.activation_cache,
            blocks,
        )

        # Then: only two matrix routes produce fresh exact gradients without claiming the graph
        assert tuple(calls) == ("matrix_multiplication", "_weight_gradient_product")
        model = configuration.model_configuration
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.input_gradient),
            expected_input.detach().cpu().numpy(),
            model.model_width,
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.weight_gradient),
            expected_weight.detach().cpu().numpy(),
            configuration.require_workload().batch_size,
        )
        _assert_fresh_contiguous(
            result,
            (blocks.residual_gradient, input_tensor, weight),
        )
        scope = KernelExecutionScope(
            "batch_backward_input_projection",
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
