"""Given/When/Then host contracts for the graph output-head backward slice."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Never, cast

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ActivationCache, ParameterRegistry
from kamerton_triton.engine.backward import _backward_output_head
from kamerton_triton.kernels import DenseBackwardResult, MatrixMultiplicationResult
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration
from tests.kernels.kernel_launch_test_support import SIMULATED_TILE_CHOICE
from tests.random_number_generation.parameter_initialization_test_support import ParameterDouble


def _view(values: object) -> TensorView:
    tensor = torch.tensor(values, dtype=torch.float32)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _forbid_route(route: str) -> Callable[..., Never]:
    def fail(*_arguments: object, **_keywords: object) -> Never:
        raise AssertionError(f"the {route} route is forbidden")

    return fail


def _graph_state(
    final_normalized: TensorView,
    output_weight: TensorView,
) -> tuple[ParameterRegistry, ActivationCache]:
    parameters = cast(
        ParameterRegistry,
        ParameterDouble({"output_projection.weight": SimpleNamespace(tensor_view=output_weight)}),
    )
    activation_cache = cast(
        ActivationCache,
        SimpleNamespace(
            final_normalization=SimpleNamespace(normalized=final_normalized),
        ),
    )
    return parameters, activation_cache


class WhenGraphOutputHeadBackwardSelectsItsFrozenRoute:
    def should_invoke_dense_backward_and_preserve_the_conditional_bias_gradient(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: the biased output head's retained input, parameter, and result gradient
        model = admitted_graph_configuration(output_bias=True).model_configuration
        final_normalized = _view([[1.0, 2.0], [3.0, 4.0]])
        output_weight = _view([[0.5, -0.25]])
        output_gradient = _view([[2.0], [-3.0]])
        input_gradient = _view([[0.25, 0.5], [0.75, 1.0]])
        weight_gradient = _view([[1.5, -2.0]])
        bias_gradient = _view([-1.0])
        parameters, activation_cache = _graph_state(final_normalized, output_weight)
        calls: list[tuple[TensorView, TensorView, TensorView]] = []

        def dense_backward(
            input_view: TensorView,
            weight: TensorView,
            result_gradient: TensorView,
            *,
            _finite_phase: object | None = None,
        ) -> DenseBackwardResult:
            assert _finite_phase is None
            calls.append((input_view, weight, result_gradient))
            return DenseBackwardResult(
                input_gradient,
                weight_gradient,
                bias_gradient,
                input_view.view_class,
                weight.view_class,
                result_gradient.view_class,
                SIMULATED_TILE_CHOICE,
                SIMULATED_TILE_CHOICE,
            )

        monkeypatch.setattr(kernels, "dense_backward", dense_backward)
        monkeypatch.setattr(
            kernels,
            "matrix_multiplication",
            _forbid_route("biasless matrix multiplication"),
        )

        # When: the private graph boundary reverses the configured output head
        result = _backward_output_head(
            model,
            parameters,
            activation_cache,
            output_gradient,
        )

        # Then: one dense call receives exact borrowed inputs and returns all three gradients
        assert calls == [(final_normalized, output_weight, output_gradient)]
        assert result.normalized_gradient is input_gradient
        assert result.weight_gradient is weight_gradient
        assert result.bias_gradient is bias_gradient

    def should_compose_two_matrix_products_without_manufacturing_a_bias_gradient(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a biasless output head and fresh results for its two ordered gradient GEMMs
        model = admitted_graph_configuration(output_bias=False).model_configuration
        final_normalized = _view([[1.0, 2.0], [3.0, 4.0]])
        output_weight = _view([[0.5, -0.25]])
        output_gradient = _view([[2.0], [-3.0]])
        normalized_gradient = _view([[0.25, 0.5], [0.75, 1.0]])
        weight_gradient = _view([[1.5, -2.0]])
        parameters, activation_cache = _graph_state(final_normalized, output_weight)
        calls: list[tuple[TensorView, TensorView]] = []
        weight_calls: list[tuple[TensorView, TensorView]] = []

        def matrix_multiplication(
            left: TensorView,
            right: TensorView,
            *,
            _finite_phase: object | None = None,
        ) -> MatrixMultiplicationResult:
            assert _finite_phase is None
            calls.append((left, right))
            return MatrixMultiplicationResult(
                normalized_gradient, left.view_class, right.view_class, SIMULATED_TILE_CHOICE
            )

        def weight_gradient_product(
            input_view: TensorView,
            gradient_view: TensorView,
            *,
            _finite_phase: object | None = None,
        ) -> WeightGradientProductResult:
            assert _finite_phase is None
            weight_calls.append((input_view, gradient_view))
            return WeightGradientProductResult(
                weight_gradient,
                input_view.view_class,
                gradient_view.view_class,
                SIMULATED_TILE_CHOICE,
            )

        monkeypatch.setattr(kernels, "dense_backward", _forbid_route("biased dense backward"))
        monkeypatch.setattr(kernels, "matrix_multiplication", matrix_multiplication)
        monkeypatch.setattr(dense_kernels, "_weight_gradient_product", weight_gradient_product)

        # When: the private graph boundary reverses the configured output head
        result = _backward_output_head(
            model,
            parameters,
            activation_cache,
            output_gradient,
        )

        # Then: input and weight equations execute in order with direct operand views
        assert calls == [(output_gradient, output_weight)]
        assert weight_calls == [(final_normalized, output_gradient)]
        assert result.normalized_gradient is normalized_gradient
        assert result.weight_gradient is weight_gradient
        assert result.bias_gradient is None
