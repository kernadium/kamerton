"""Given/When/Then physical proof for final graph RMSNorm backward."""

from __future__ import annotations

import pytest
import torch
from kamerton_python_shared.graph.records import (
    FinalNormalizationBackwardRecord,
    OutputHeadBackwardRecord,
)
from kamerton_python_test_support.graph_operations import trace_operations

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import TensorView, TensorViewClass
from kamerton_triton.engine import ActivationCache, ParameterRegistry, forward, initialize
from kamerton_triton.engine.backward import (
    _backward_final_normalization,
    _backward_output_head,
)
from kamerton_triton.engine.cache.activation_cache import require_activation_cache
from kamerton_triton.kernels import (
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    RmsNormForwardCache,
)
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


def _trace_backward_operations(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    calls = trace_operations(
        monkeypatch,
        kernels,
        (
            "dense_backward",
            "matrix_multiplication",
            "rms_norm_backward",
        ),
    )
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


def _expected_backward(
    cache: RmsNormForwardCache,
    normalized_gradient: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    residual = torch_backend.logical_tensor(cache.residual_stream).to(torch.float64)
    scale = torch_backend.logical_tensor(cache.normalization_scale).to(torch.float64)
    inverse = torch_backend.logical_tensor(cache.inverse_root_mean_square).to(torch.float64)
    gradient = normalized_gradient.to(torch.float64)
    row_inverse = inverse[:, None]
    scaled_gradient = gradient * scale
    projection = torch.sum(scaled_gradient * residual, dim=1, keepdim=True) / residual.shape[1]
    input_gradient = scaled_gradient * row_inverse - residual * (row_inverse**3) * projection
    scale_gradient = torch.sum(gradient * residual * row_inverse, dim=0)
    return input_gradient, scale_gradient


def _assert_fresh_contiguous(
    result: FinalNormalizationBackwardRecord[TensorView],
    borrowed: tuple[TensorView, ...],
) -> None:
    outputs = (result.residual_gradient, result.normalization_scale_gradient)
    assert all(
        output.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR for output in outputs
    )
    identities = {
        *(view.descriptor.storage_identity for view in borrowed),
        *(output.descriptor.storage_identity for output in outputs),
    }
    assert len(identities) == len(borrowed) + len(outputs)


def _assert_cache_boundaries(
    activation_cache: ActivationCache,
    configuration_sha256: str,
    output_head: OutputHeadBackwardRecord[TensorView],
    scope: KernelExecutionScope,
    registry: ParameterRegistry,
) -> None:
    with pytest.raises(KernelError) as replay:
        _backward_final_normalization(activation_cache, output_head)
    assert replay.value.code is KernelErrorCode.STALE_OR_MISSING_CACHE
    assert (
        require_activation_cache(
            activation_cache,
            configuration_sha256,
            scope,
            registry,
        )
        is activation_cache
    )


def _projection_calls(output_bias: bool) -> tuple[str, ...]:
    return (
        ("dense_backward",)
        if output_bias
        else ("matrix_multiplication", "_weight_gradient_product")
    )


class WhenGraphFinalNormalizationBackwardRunsOnGpu:
    @pytest.mark.parametrize("output_bias", (False, True), ids=("biasless", "biased"))
    def should_chain_the_output_head_and_preserve_only_graph_cache_authority(
        self,
        output_bias: bool,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one complete graph cache and its output as a deterministic upstream gradient
        anchor = require_gpu_anchor()
        configuration = admitted_graph_configuration(output_bias=output_bias)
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
            batch_identity="batch_backward_final_rms",
        )
        output_weight = registry["output_projection.weight"].tensor_view
        output_gradient = forward_result.output
        expected_normalized = torch_backend.logical_tensor(output_gradient) @ (
            torch_backend.logical_tensor(output_weight)
        )
        final_cache = forward_result.activation_cache.final_normalization.normalization
        expected_residual, expected_scale = _expected_backward(
            final_cache,
            expected_normalized,
        )
        calls = _trace_backward_operations(monkeypatch)

        # When: output projection and final RMSNorm execute in exact reverse order
        output_head = _backward_output_head(
            configuration.model_configuration,
            registry,
            forward_result.activation_cache,
            output_gradient,
        )
        result = _backward_final_normalization(
            forward_result.activation_cache,
            output_head,
        )

        # Then: the route, equations, ownership, and nested one-use boundary are exact
        assert tuple(calls) == (*_projection_calls(output_bias), "rms_norm_backward")
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.residual_gradient),
            expected_residual.detach().cpu().numpy(),
            configuration.model_configuration.model_width,
        )
        assert_within_fp32_engine_envelope(
            torch_backend.logical_tensor(result.normalization_scale_gradient),
            expected_scale.detach().cpu().numpy(),
            configuration.require_workload().batch_size,
        )
        _assert_fresh_contiguous(
            result,
            (
                output_head.normalized_gradient,
                final_cache.residual_stream,
                final_cache.normalization_scale,
                final_cache.mean_square,
                final_cache.inverse_root_mean_square,
            ),
        )
        scope = KernelExecutionScope(
            "batch_backward_final_rms",
            registry.parameter_generation_id,
        )
        _assert_cache_boundaries(
            forward_result.activation_cache,
            configuration.configuration_sha256,
            output_head,
            scope,
            registry,
        )
