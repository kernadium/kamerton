"""Given/When/Then CPU contract for each kernel's device-route refusal code and exact text."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import pytest

from kamerton_triton._internal import torch_backend
from kamerton_triton.kernels import (
    KernelError,
    KernelErrorCode,
    KernelExecutionScope,
    dense_forward,
    matrix_multiplication,
    mean_squared_error_forward,
    residual_backward,
    residual_forward,
    rms_norm_forward,
)
from tests.kernels.kernel_view_test_support import view

_SCOPE = KernelExecutionScope("device_route_batch", "9" * 64)
_AUTOGRAD_TEXT = "Triton engine tensors must not request framework autograd"


@dataclass(frozen=True, slots=True)
class _DeviceFailure:
    """One device predicate forced to the answer that makes the route refuse."""

    predicate: str
    answer: bool
    code: KernelErrorCode


_MISMATCH = _DeviceFailure("same_device", False, KernelErrorCode.DEVICE_MISMATCH)
_AUTOGRAD = _DeviceFailure("requires_grad", True, KernelErrorCode.AUTOGRAD_TENSOR_UNSUPPORTED)
_NO_GPU = _DeviceFailure("has_executable_gpu_device", False, KernelErrorCode.GPU_DEVICE_UNAVAILABLE)


def _dense() -> object:
    return dense_forward(
        view([[1.0, 2.0], [3.0, 4.0]]),
        view([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        view([0.5, -1.0, 2.0]),
    )


def _rms_norm() -> object:
    return rms_norm_forward(view([[1.0, 2.0]]), view([1.0, 1.0]), 1.0e-6, _SCOPE)


def _mean_squared_error() -> object:
    return mean_squared_error_forward(view([[1.0, 2.0]]), view([[0.5, 1.5]]), _SCOPE)


def _residual_forward() -> object:
    return residual_forward(view([[1.0, 2.0]]), view([[3.0, 4.0]]))


def _residual_backward() -> object:
    return residual_backward(view([[1.0, 2.0]]))


def _matrix_multiplication() -> object:
    return matrix_multiplication(view([[1.0, 2.0]]), view([[3.0], [4.0]]))


class WhenAKernelDeviceRouteRefuses:
    @pytest.mark.parametrize(
        ("operation", "failure", "message"),
        (
            pytest.param(
                _dense, _MISMATCH, "dense operands must share one device", id="dense-mismatch"
            ),
            pytest.param(_dense, _AUTOGRAD, _AUTOGRAD_TEXT, id="dense-autograd"),
            pytest.param(
                _dense,
                _NO_GPU,
                "no executable CUDA/ROCm Torch device is available; CPU fallback is forbidden",
                id="dense-no-gpu",
            ),
            pytest.param(
                _rms_norm,
                _MISMATCH,
                "RMSNorm operands must share one device",
                id="rms-norm-mismatch",
            ),
            pytest.param(_rms_norm, _AUTOGRAD, _AUTOGRAD_TEXT, id="rms-norm-autograd"),
            pytest.param(
                _rms_norm,
                _NO_GPU,
                "no executable CUDA/ROCm Torch device is available; CPU fallback is forbidden",
                id="rms-norm-no-gpu",
            ),
            pytest.param(
                _mean_squared_error,
                _MISMATCH,
                "mean-squared-error operands must share one exact device",
                id="mean-squared-error-mismatch",
            ),
            pytest.param(
                _mean_squared_error, _AUTOGRAD, _AUTOGRAD_TEXT, id="mean-squared-error-autograd"
            ),
            pytest.param(
                _mean_squared_error,
                _NO_GPU,
                "no executable CUDA/ROCm device is available; CPU fallback is forbidden",
                id="mean-squared-error-no-gpu",
            ),
            pytest.param(
                _residual_forward,
                _MISMATCH,
                "residual operands must inhabit the same exact GPU device",
                id="residual-forward-mismatch",
            ),
            pytest.param(
                _residual_forward, _AUTOGRAD, _AUTOGRAD_TEXT, id="residual-forward-autograd"
            ),
            pytest.param(
                _residual_forward,
                _NO_GPU,
                "no executable CUDA/ROCm Torch device is available; CPU fallback is forbidden",
                id="residual-forward-no-gpu",
            ),
            pytest.param(
                _residual_backward, _AUTOGRAD, _AUTOGRAD_TEXT, id="residual-backward-autograd"
            ),
            pytest.param(
                _residual_backward,
                _NO_GPU,
                "no executable CUDA/ROCm Torch device is available; CPU fallback is forbidden",
                id="residual-backward-no-gpu",
            ),
            pytest.param(
                _matrix_multiplication,
                _MISMATCH,
                "matrix_multiplication operands changed device",
                id="generic-route-mismatch",
            ),
            pytest.param(
                _matrix_multiplication, _AUTOGRAD, _AUTOGRAD_TEXT, id="generic-route-autograd"
            ),
            pytest.param(
                _matrix_multiplication,
                _NO_GPU,
                "no executable CUDA/ROCm device is available; CPU fallback is forbidden",
                id="generic-route-no-gpu",
            ),
        ),
    )
    def should_refuse_with_the_kernels_own_code_and_exact_text(
        self,
        monkeypatch: pytest.MonkeyPatch,
        operation: Callable[[], object],
        failure: _DeviceFailure,
        message: str,
    ) -> None:
        # Given: CPU operands that pass every earlier check, and one device predicate forced
        monkeypatch.setattr(torch_backend, failure.predicate, lambda *_views: failure.answer)

        # When: the kernel reaches its device route
        with pytest.raises(KernelError) as raised:
            operation()

        # Then: the refusal carries the route's code and the kernel's own text, byte for byte
        assert raised.value.code is failure.code
        assert str(raised.value) == message
