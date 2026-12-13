"""Host launch-boundary proofs that value-only operators never build caches."""

import importlib
from collections.abc import Callable
from typing import Never

import pytest
import torch

from kamerton_triton import kernels
from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView
from tests.kernels.activation.activation_test_support import install_fake_route as activation_route
from tests.kernels.kernel_view_test_support import view
from tests.kernels.mean_squared_error.mean_squared_error_test_support import (
    install_fake_route as mse_route,
)
from tests.kernels.rms_norm.test_rms_norm_contract import _install_fake_route as rms_route
from tests.kernels.softmax_cross_entropy.softmax_cross_entropy_test_support import (
    install_fake_route as softmax_route,
)


def forbid_backward_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail on every cached operator and graph publication boundary during prediction."""

    def forbidden(*_arguments: object, **_keywords: object) -> Never:
        raise AssertionError("no-retain prediction created backward authority")

    for module_name, function_name in (
        ("engine.forward", "create_activation_cache"),
        ("kernels.rms_norm.rms_norm", "create_cache"),
        ("kernels.activation.swiglu", "create_swiglu_cache"),
        ("kernels.mean_squared_error.mean_squared_error", "create_mean_squared_error_cache"),
        ("kernels.softmax_cross_entropy.softmax_cross_entropy", "create_cache"),
    ):
        module = importlib.import_module(f"kamerton_triton.{module_name}")
        monkeypatch.setattr(module, function_name, forbidden)


@pytest.mark.parametrize(
    ("operation", "install"),
    [
        pytest.param(kernels.swiglu_value, activation_route, id="swiglu"),
        pytest.param(kernels.mean_squared_error_value, mse_route, id="mse"),
    ],
)
class WhenValueOnlyOperatorsUseExistingLaunchBoundaries:
    def should_return_only_fresh_values_without_a_cache(
        self,
        monkeypatch: pytest.MonkeyPatch,
        operation: Callable[[TensorView, TensorView], TensorView],
        install: Callable[[pytest.MonkeyPatch], object],
    ) -> None:
        # Given: existing host launch fakes and cache constructors that always fail
        install(monkeypatch)
        forbid_backward_caches(monkeypatch)
        source = view([[1.0, 2.0]])

        # When: the uncached public operator is executed
        result = operation(source, source)

        # Then: only one new value is returned and no backward authority was constructed
        assert type(result) is TensorView
        assert result.descriptor.storage_identity != source.descriptor.storage_identity


class WhenValueOnlyOperatorsOmitBackwardStatistics:
    def should_allocate_no_rms_statistics_when_only_normalized_values_are_requested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the existing RMS fake verifies null statistic pointers in the no-retain route
        rms_route(monkeypatch)
        forbid_backward_caches(monkeypatch)
        allocated: list[tuple[int, ...]] = []
        original = torch_backend.allocate_tensor

        def allocate(anchor: TensorView, shape: tuple[int, ...], dtype: ElementDataType) -> object:
            allocated.append(shape)
            return original(anchor, shape, dtype)

        monkeypatch.setattr(torch_backend, "allocate_tensor", allocate)

        # When: a two-row RMS normalization requests only its compute output
        result = kernels.rms_norm_value(view([[1.0, 2.0], [3.0, 4.0]]), view([1.0, 1.0]), 1e-5)

        # Then: neither batch-sized backward statistic was allocated or cached
        assert result.descriptor.shape_dimensions == (2, 2)
        assert allocated == [(2, 2)]

    def should_allocate_no_softmax_probability_when_only_loss_is_requested(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Given: the existing softmax fake verifies a null probability pointer
        softmax_route(monkeypatch)
        forbid_backward_caches(monkeypatch)
        allocated: list[tuple[int, ...]] = []
        original = torch_backend.allocate_tensor

        def allocate(anchor: TensorView, shape: tuple[int, ...], dtype: ElementDataType) -> object:
            allocated.append(shape)
            return original(anchor, shape, dtype)

        monkeypatch.setattr(torch_backend, "allocate_tensor", allocate)

        # When: scalar cross-entropy uses the same target preflight and ordered row reduction
        result = kernels.softmax_cross_entropy_value(
            view([[1.0, 2.0], [3.0, 4.0]]), view([0, 1], dtype=torch.uint32)
        )

        # Then: only the scalar result and temporary row reduction are allocated
        assert result.descriptor.shape_dimensions == ()
        assert allocated == [(), (2,)]
