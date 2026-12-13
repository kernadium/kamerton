"""Given/When/Then host contracts for selected graph-loss backward."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Never, cast

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.forward_runtime import TorchEngineDeviceOperations
from kamerton_triton.configuration import LossIdentity
from kamerton_triton.data_type import ElementDataType, NormalizedLayoutTransform, TensorView
from kamerton_triton.engine import ActivationCache
from kamerton_triton.engine.backward import _backward_selected_loss
from kamerton_triton.kernels import (
    KernelExecutionScope,
    MeanSquaredErrorBackwardResult,
    MeanSquaredErrorForwardCache,
    MeanSquaredErrorForwardResult,
    SoftmaxCrossEntropyBackwardResult,
    SoftmaxCrossEntropyForwardCache,
    SoftmaxCrossEntropyForwardResult,
)
from tests.engine.graph.graph_forward_test_support import admitted_graph_configuration


def _view(values: object, *, dtype: torch.dtype = torch.float32) -> TensorView:
    tensor = torch.tensor(values, dtype=dtype)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _graph_cache(output: TensorView) -> ActivationCache:
    return cast(
        ActivationCache,
        SimpleNamespace(
            output=output,
            batch_identity="batch_loss",
            parameter_generation_id="1" * 64,
        ),
    )


def _forbid_route(route: str) -> Callable[..., Never]:
    def fail(*_arguments: object, **_keywords: object) -> Never:
        raise AssertionError(f"the {route} route is forbidden")

    return fail


def _assert_unit_gradient(loss_gradient: TensorView, output: TensorView) -> None:
    assert loss_gradient.descriptor.shape_dimensions == ()
    assert loss_gradient.descriptor.element_dtype is ElementDataType.FP32
    assert torch_backend.same_device(loss_gradient, output)
    assert torch_backend.logical_tensor(loss_gradient).item() == 1.0


class WhenGraphSelectedLossBackwardChoosesItsFrozenRoute:
    def should_compose_mean_squared_error_forward_and_backward_with_a_unit_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an MSE graph output, floating target, and private loss results
        model = admitted_graph_configuration(
            loss_identity=LossIdentity.MEAN_SQUARED_ERROR,
        ).require_workload()
        output = _view([[1.0, 2.0], [3.0, 4.0]])
        target = _view([[0.0, 1.0], [2.0, 3.0]])
        loss = _view(1.0)
        output_gradient = _view([[0.5, 0.5], [0.5, 0.5]])
        forward_cache = cast(MeanSquaredErrorForwardCache, object())
        scope = KernelExecutionScope("batch_loss", "1" * 64)
        calls: list[str] = []

        def forward(
            prediction: TensorView,
            observed_target: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> MeanSquaredErrorForwardResult:
            assert _finite_phase is None
            calls.append("mean_squared_error_forward")
            assert (prediction, observed_target, observed_scope) == (output, target, scope)
            return MeanSquaredErrorForwardResult(
                loss,
                forward_cache,
                prediction.view_class,
                observed_target.view_class,
            )

        def backward(
            cache: MeanSquaredErrorForwardCache,
            loss_gradient: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> MeanSquaredErrorBackwardResult:
            assert _finite_phase is None
            calls.append("mean_squared_error_backward")
            assert cache is forward_cache
            assert observed_scope == scope
            _assert_unit_gradient(loss_gradient, output)
            return MeanSquaredErrorBackwardResult(output_gradient, loss_gradient.view_class)

        monkeypatch.setattr(kernels, "mean_squared_error_forward", forward)
        monkeypatch.setattr(kernels, "mean_squared_error_backward", backward)
        monkeypatch.setattr(
            kernels,
            "softmax_cross_entropy_forward",
            _forbid_route("softmax cross entropy"),
        )

        # When: the private graph boundary evaluates and reverses its configured loss
        result = _backward_selected_loss(
            model, _graph_cache(output), target, device_operations=TorchEngineDeviceOperations()
        )

        # Then: the exact loss pair executes in order and only complete results return
        assert calls == ["mean_squared_error_forward", "mean_squared_error_backward"]
        assert result.loss is loss
        assert result.output_gradient is output_gradient

    def should_compose_softmax_cross_entropy_forward_and_backward_with_a_unit_seed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a classification graph output, uint32 target, and private loss results
        model = admitted_graph_configuration(
            loss_identity=LossIdentity.SOFTMAX_CROSS_ENTROPY,
        ).require_workload()
        output = _view([[1.0, 2.0], [3.0, 4.0]])
        target = _view([1, 0], dtype=torch.uint32)
        loss = _view(0.75)
        output_gradient = _view([[0.125, -0.125], [-0.2, 0.2]])
        forward_cache = cast(SoftmaxCrossEntropyForwardCache, object())
        scope = KernelExecutionScope("batch_loss", "1" * 64)
        calls: list[str] = []

        def forward(
            logits: TensorView,
            class_index: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> SoftmaxCrossEntropyForwardResult:
            assert _finite_phase is None
            calls.append("softmax_cross_entropy_forward")
            assert (logits, class_index, observed_scope) == (output, target, scope)
            return SoftmaxCrossEntropyForwardResult(
                loss,
                forward_cache,
                logits.view_class,
                class_index.view_class,
            )

        def backward(
            cache: SoftmaxCrossEntropyForwardCache,
            loss_gradient: TensorView,
            observed_scope: KernelExecutionScope,
            *,
            _finite_phase: object | None = None,
        ) -> SoftmaxCrossEntropyBackwardResult:
            assert _finite_phase is None
            calls.append("softmax_cross_entropy_backward")
            assert cache is forward_cache
            assert observed_scope == scope
            _assert_unit_gradient(loss_gradient, output)
            return SoftmaxCrossEntropyBackwardResult(
                output_gradient,
                loss_gradient.view_class,
            )

        monkeypatch.setattr(kernels, "softmax_cross_entropy_forward", forward)
        monkeypatch.setattr(kernels, "softmax_cross_entropy_backward", backward)
        monkeypatch.setattr(
            kernels,
            "mean_squared_error_forward",
            _forbid_route("mean squared error"),
        )

        # When: the private graph boundary evaluates and reverses its configured loss
        result = _backward_selected_loss(
            model, _graph_cache(output), target, device_operations=TorchEngineDeviceOperations()
        )

        # Then: the exact loss pair executes in order and only complete results return
        assert calls == ["softmax_cross_entropy_forward", "softmax_cross_entropy_backward"]
        assert result.loss is loss
        assert result.output_gradient is output_gradient
