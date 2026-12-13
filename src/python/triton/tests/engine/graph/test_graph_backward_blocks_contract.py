"""Given/When/Then host contracts for private reverse-block composition."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from types import SimpleNamespace
from typing import cast

import pytest
import torch
from kamerton_python_shared.graph.records import (
    BlockBackwardRecord,
    FinalNormalizationBackwardRecord,
)

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ActivationCache, BlockActivationCacheEntry, ParameterRegistry
from kamerton_triton.engine.backward import (
    _backward_block,
    _backward_blocks,
)
from kamerton_triton.kernels import (
    KernelExecutionScope,
    MatrixMultiplicationResult,
    ResidualBackwardResult,
    ResidualForwardResult,
    RmsNormBackwardResult,
    RmsNormForwardCache,
    SwiGluBackwardResult,
    SwiGluForwardCache,
)
from kamerton_triton.kernels.dense import dense as dense_kernels
from kamerton_triton.kernels.dense.dense import WeightGradientProductResult
from tests.kernels.kernel_launch_test_support import SIMULATED_TILE_CHOICE
from tests.random_number_generation.parameter_initialization_test_support import ParameterDouble

backward_module = importlib.import_module("kamerton_triton.engine.backward")


def _view(value: float) -> TensorView:
    tensor = torch.tensor([[value]], dtype=torch.float32)
    return torch_backend.admit_tensor(tensor, NormalizedLayoutTransform.identity(2))


def _views() -> dict[str, TensorView]:
    names = (
        "normalized",
        "gated",
        "next",
        "down_weight_parameter",
        "up_weight_parameter",
        "gate_weight_parameter",
        "identity_gradient",
        "down_result_gradient",
        "down_input_gradient",
        "down_weight_gradient",
        "gated_branch_up_gradient",
        "gated_branch_gate_gradient",
        "up_input_gradient",
        "up_weight_gradient",
        "gate_input_gradient",
        "gate_weight_gradient",
        "normalized_gradient",
        "normalization_input_gradient",
        "normalization_scale_gradient",
        "residual_gradient",
    )
    return {name: _view(float(index + 1)) for index, name in enumerate(names)}


def _block_state(
    views: dict[str, TensorView],
) -> tuple[ParameterRegistry, BlockActivationCacheEntry]:
    prefix = "blocks.00000003."
    parameters = cast(
        ParameterRegistry,
        ParameterDouble(
            {
                prefix + "down_projection.weight": SimpleNamespace(
                    tensor_view=views["down_weight_parameter"]
                ),
                prefix + "up_projection.weight": SimpleNamespace(
                    tensor_view=views["up_weight_parameter"]
                ),
                prefix + "gate_projection.weight": SimpleNamespace(
                    tensor_view=views["gate_weight_parameter"]
                ),
            }
        ),
    )
    block = BlockActivationCacheEntry(
        3,
        cast(RmsNormForwardCache, object()),
        views["normalized"],
        _view(31.0),
        cast(SwiGluForwardCache, object()),
        views["gated"],
        _view(32.0),
    )
    return parameters, block


class _BlockKernelDouble:
    def __init__(
        self,
        views: dict[str, TensorView],
        block: BlockActivationCacheEntry,
        scope: KernelExecutionScope,
    ) -> None:
        self.views = views
        self.block = block
        self.scope = scope
        self.calls: list[str] = []
        self.matrix_calls: list[tuple[TensorView, TensorView]] = []
        self.weight_gradient_calls: list[tuple[TensorView, TensorView]] = []
        self._matrix_outputs: Iterator[TensorView] = iter(
            views[name]
            for name in (
                "down_input_gradient",
                "up_input_gradient",
                "gate_input_gradient",
            )
        )
        self._weight_gradient_outputs: Iterator[TensorView] = iter(
            views[name]
            for name in (
                "down_weight_gradient",
                "up_weight_gradient",
                "gate_weight_gradient",
            )
        )

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(kernels, "residual_backward", self.residual_backward)
        monkeypatch.setattr(kernels, "matrix_multiplication", self.matrix_multiplication)
        monkeypatch.setattr(dense_kernels, "_weight_gradient_product", self.weight_gradient_product)
        monkeypatch.setattr(
            kernels,
            "swiglu_backward",
            self.swiglu_backward,
        )
        monkeypatch.setattr(kernels, "residual_forward", self.residual_forward)
        monkeypatch.setattr(kernels, "rms_norm_backward", self.rms_norm_backward)

    def residual_backward(
        self,
        result_gradient: TensorView,
        *,
        _finite_phase: object | None = None,
    ) -> ResidualBackwardResult:
        assert _finite_phase is None
        self.calls.append("residual_backward")
        assert result_gradient is self.views["next"]
        return ResidualBackwardResult(
            self.views["identity_gradient"],
            self.views["down_result_gradient"],
            result_gradient.view_class,
        )

    def matrix_multiplication(
        self,
        left: TensorView,
        right: TensorView,
        *,
        _finite_phase: object | None = None,
    ) -> MatrixMultiplicationResult:
        assert _finite_phase is None
        self.calls.append("matrix_multiplication")
        self.matrix_calls.append((left, right))
        return MatrixMultiplicationResult(
            next(self._matrix_outputs), left.view_class, right.view_class, SIMULATED_TILE_CHOICE
        )

    def weight_gradient_product(
        self,
        input_view: TensorView,
        result_gradient: TensorView,
        *,
        _finite_phase: object | None = None,
    ) -> WeightGradientProductResult:
        assert _finite_phase is None
        self.calls.append("_weight_gradient_product")
        self.weight_gradient_calls.append((input_view, result_gradient))
        return WeightGradientProductResult(
            next(self._weight_gradient_outputs),
            input_view.view_class,
            result_gradient.view_class,
            SIMULATED_TILE_CHOICE,
        )

    def swiglu_backward(
        self,
        swiglu_cache: SwiGluForwardCache,
        result_gradient: TensorView,
        scope: KernelExecutionScope,
        *,
        _finite_phase: object | None = None,
    ) -> SwiGluBackwardResult:
        assert _finite_phase is None
        self.calls.append("swiglu_backward")
        assert (swiglu_cache, result_gradient) == (
            self.block.swiglu,
            self.views["down_input_gradient"],
        )
        assert scope == self.scope
        return SwiGluBackwardResult(
            self.views["gated_branch_up_gradient"],
            self.views["gated_branch_gate_gradient"],
            result_gradient.view_class,
        )

    def residual_forward(
        self,
        left: TensorView,
        right: TensorView,
        *,
        _finite_phase: object | None = None,
    ) -> ResidualForwardResult:
        assert _finite_phase is None
        self.calls.append("residual_forward")
        output_name = (
            "normalized_gradient"
            if self.calls.count("residual_forward") == 1
            else "residual_gradient"
        )
        return ResidualForwardResult(self.views[output_name], left.view_class, right.view_class)

    def rms_norm_backward(
        self,
        cache: RmsNormForwardCache,
        result_gradient: TensorView,
        scope: KernelExecutionScope,
        *,
        _finite_phase: object | None = None,
    ) -> RmsNormBackwardResult:
        assert _finite_phase is None
        self.calls.append("rms_norm_backward")
        assert (cache, result_gradient) == (
            self.block.normalization,
            self.views["normalized_gradient"],
        )
        assert scope == self.scope
        return RmsNormBackwardResult(
            self.views["normalization_input_gradient"],
            self.views["normalization_scale_gradient"],
            result_gradient.view_class,
        )


class WhenOneGraphBlockRunsInReverse:
    def should_invoke_only_frozen_bias_free_primitives_in_exact_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: one retained block, its exact parameters, and a next-residual gradient
        views = _views()
        parameters, block = _block_state(views)
        scope = KernelExecutionScope("batch_blocks", "3" * 64)
        double = _BlockKernelDouble(views, block, scope)
        double.install(monkeypatch)

        # When: the private single-block boundary reverses the frozen topology
        result = _backward_block(parameters, block, views["next"], scope)

        # Then: leaf operations, projection operands, and complete parameter results are exact
        assert double.calls == [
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
        ]
        assert [right for _left, right in double.matrix_calls] == [
            views["down_weight_parameter"],
            views["up_weight_parameter"],
            views["gate_weight_parameter"],
        ]
        assert [left for left, _grad in double.weight_gradient_calls] == [
            views["gated"],
            views["normalized"],
            views["normalized"],
        ]
        assert result.block_number == 3
        assert result.residual_gradient is views["residual_gradient"]
        assert result.normalization_scale_gradient is views["normalization_scale_gradient"]
        assert result.up_projection_weight_gradient is views["up_weight_gradient"]
        assert result.gate_projection_weight_gradient is views["gate_weight_gradient"]
        assert result.down_projection_weight_gradient is views["down_weight_gradient"]


class WhenAllGraphBlocksRunInReverse:
    def should_execute_descending_and_retain_results_in_canonical_ascending_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: two ordered cache entries and distinct private reverse results
        upstream = _view(1.0)
        block_zero = cast(BlockActivationCacheEntry, SimpleNamespace(block_number=0))
        block_one = cast(BlockActivationCacheEntry, SimpleNamespace(block_number=1))
        result_zero = BlockBackwardRecord(0, _view(2.0), *(_view(3.0) for _ in range(4)))
        result_one = BlockBackwardRecord(1, _view(7.0), *(_view(8.0) for _ in range(4)))
        scope = KernelExecutionScope("batch_all_blocks", "4" * 64)
        cache = cast(
            ActivationCache,
            SimpleNamespace(
                blocks=(block_zero, block_one),
                batch_identity=scope.batch_identity,
                parameter_generation_id=scope.parameter_generation_id,
            ),
        )
        calls: list[tuple[int, TensorView, KernelExecutionScope]] = []

        def backward_block(
            _parameters: ParameterRegistry,
            block: BlockActivationCacheEntry,
            gradient: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> BlockBackwardRecord[TensorView]:
            assert _finite_phase is None
            calls.append((block.block_number, gradient, observed_scope))
            return result_zero if block.block_number == 0 else result_one

        monkeypatch.setattr(backward_module, "_backward_block", backward_block)

        # When: the private all-block boundary consumes the final-normalization gradient
        result = _backward_blocks(
            cast(ParameterRegistry, object()),
            cache,
            FinalNormalizationBackwardRecord(upstream, _view(12.0)),
        )

        # Then: reverse execution and canonical parameter-gradient ordering both remain explicit
        assert calls == [(1, upstream, scope), (0, result_one.residual_gradient, scope)]
        assert result.residual_gradient is result_zero.residual_gradient
        assert result.blocks == (result_zero, result_one)
