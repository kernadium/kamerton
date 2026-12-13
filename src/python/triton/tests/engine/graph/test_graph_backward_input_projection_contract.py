"""Given/When/Then host contract for graph input-projection backward."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Never, cast

import pytest
import torch
from kamerton_python_shared.graph.records import (
    BlockBackwardRecord,
    BlocksBackwardRecord,
)

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ActivationCache, ParameterRegistry
from kamerton_triton.engine.backward import (
    _backward_input_projection,
)
from kamerton_triton.kernels import MatrixMultiplicationResult
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.kernels.kernel_launch_test_support import SIMULATED_TILE_CHOICE
from tests.random_number_generation.parameter_initialization_test_support import ParameterDouble


def _view(values: object) -> TensorView:
    tensor = torch.tensor(values, dtype=torch.float32)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


class WhenGraphInputProjectionRunsBackward:
    def should_compose_only_two_matrix_products_without_a_bias_gradient(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: retained graph input, input weight, and the all-block residual gradient
        input_tensor = _view(((0.25, -0.75, 1.5), (0.5, -1.0, 2.0)))
        weight = _view(
            (
                (0.1, 0.2, 0.3),
                (0.4, 0.5, 0.6),
                (0.7, 0.8, 0.9),
                (1.0, 1.1, 1.2),
            ),
        )
        residual_gradient = _view(((0.5, -0.25, 0.75, 1.0), (-1.0, 0.5, 0.25, -0.5)))
        input_gradient = _view(((1.0, 2.0, 3.0), (4.0, 5.0, 6.0)))
        weight_gradient = _view(
            (
                (0.1, 0.2, 0.3),
                (0.4, 0.5, 0.6),
                (0.7, 0.8, 0.9),
                (1.0, 1.1, 1.2),
            ),
        )
        parameters = cast(
            ParameterRegistry,
            ParameterDouble({"input_projection.weight": SimpleNamespace(tensor_view=weight)}),
        )
        activation_cache = cast(
            ActivationCache,
            SimpleNamespace(input_tensor=input_tensor),
        )
        blocks: BlocksBackwardRecord[TensorView, BlockBackwardRecord[TensorView]] = (
            BlocksBackwardRecord(residual_gradient, ())
        )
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
                input_gradient, left.view_class, right.view_class, SIMULATED_TILE_CHOICE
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

        def forbid_dense(*_arguments: object, **_keywords: object) -> Never:
            raise AssertionError("the bias-free input projection cannot invoke dense_backward")

        monkeypatch.setattr(kernels, "matrix_multiplication", matrix_multiplication)
        monkeypatch.setattr(dense_kernels, "_weight_gradient_product", weight_gradient_product)
        monkeypatch.setattr(kernels, "dense_backward", forbid_dense)

        # When: the private boundary reverses only the graph input projection
        result = _backward_input_projection(parameters, activation_cache, blocks)

        # Then: input and weight equations use exact operands directly without a bias result
        assert calls == [(residual_gradient, weight)]
        assert weight_calls == [(input_tensor, residual_gradient)]
        assert result.input_gradient is input_gradient
        assert result.weight_gradient is weight_gradient
