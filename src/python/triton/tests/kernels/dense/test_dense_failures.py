"""Given/When/Then failure-boundary tests for Triton dense operations."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import NoReturn

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import KernelError, KernelErrorCode, dense_backward, dense_forward
from kamerton_triton.kernels._nonfinite import require_finite_or_defer, select_nonfinite_flag
from kamerton_triton.kernels.dense import dense as dense_module
from tests.kernels.kernel_launch_test_support import (
    FAKE_DEFAULT_TILE,
    replay_default_tiles,
    strict_launch,
)
from tests.kernels.kernel_view_test_support import require_gpu


class _LaunchableKernelDouble:
    cache_key = "dense-failure-kernel-source"

    def __init__(self, launch_error: Exception | None = None) -> None:
        self._launch_error = launch_error

    def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
        del grid
        return strict_launch(self._launch)

    def _launch(self, *arguments: object, **options: object) -> None:
        del arguments, options
        if self._launch_error is not None:
            raise self._launch_error


def _kernel_module(launch_error: Exception | None = None) -> object:
    kernel = _LaunchableKernelDouble(launch_error)
    return SimpleNamespace(
        TILE_CANDIDATES=(FAKE_DEFAULT_TILE,),
        DEFAULT_TILE=FAKE_DEFAULT_TILE,
        TRITON_VERSION="fake-triton",
        _clear_flag_kernel=kernel,
        _strided_matrix_product_kernel=kernel,
        _strided_matrix_product_autotuned_kernel=kernel,
        _dense_bias_gradient_kernel=kernel,
    )


def _view(
    values: object,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> TensorView:
    tensor = torch.tensor(values, dtype=dtype, device=device)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def _valid_operands(
    *, device: torch.device | None = None
) -> tuple[TensorView, TensorView, TensorView, TensorView]:
    return (
        _view([[1.0, 2.0], [3.0, 4.0]], device=device),
        _view([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], device=device),
        _view([0.5, -1.0, 2.0], device=device),
        _view([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], device=device),
    )


def _capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected dense kernel execution to fail")


def _publication_recorder(published: list[object]) -> Callable[[object], None]:
    def record(tensor: object) -> None:
        published.append(tensor)

    return record


class WhenDenseWrapperPreconditionsOrResourcesFail:
    def should_refuse_before_dispatch_when_operand_devices_differ(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: shape-compatible operands whose authenticated device identities differ
        input_view, weight, bias, _result_gradient = _valid_operands()
        monkeypatch.setattr(torch_backend, "same_device", lambda _left, _right: False)

        # When: dense forward binds its common execution route
        error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))

        # Then: device mismatch is distinct from unavailable-device or launch failures
        assert error.code is KernelErrorCode.DEVICE_MISMATCH

    def should_map_output_allocation_failure_before_any_launch(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: valid operands and a backend whose first fresh output allocation is exhausted
        input_view, weight, bias, _result_gradient = _valid_operands()
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(dense_module, "_load_kernel_module", _kernel_module)

        def fail_allocation(*arguments: object, **keywords: object) -> NoReturn:
            del arguments, keywords
            raise MemoryError("simulated output exhaustion")

        monkeypatch.setattr(torch_backend, "allocate_tensor", fail_allocation)

        # When: dense forward attempts to allocate its first private result
        error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))

        # Then: allocation has its stable refusal and the original exhaustion remains chained
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert isinstance(error.__cause__, MemoryError)

    def should_map_control_flag_allocation_failure(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: an admitted reference whose strict control allocation fails in the backend
        reference = _view([[1.0]])

        def fail_flag(_reference: TensorView) -> NoReturn:
            raise RuntimeError("simulated flag allocation failure")

        monkeypatch.setattr(torch_backend, "allocate_control_flag", fail_flag)

        # When: the wrapper requests its private nonfinite flag
        error = _capture_kernel_error(lambda: select_nonfinite_flag(reference, None))

        # Then: control allocation uses the same stable output-allocation refusal
        assert error.code is KernelErrorCode.OUTPUT_ALLOCATION_FAILED
        assert isinstance(error.__cause__, RuntimeError)

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param("forward", id="dense-forward"),
            pytest.param("backward", id="dense-backward"),
        ],
    )
    def should_map_launch_failure_without_publishing_outputs(
        self,
        monkeypatch: pytest.MonkeyPatch,
        operation: str,
    ) -> None:
        # Given: valid CPU-backed wrappers promoted to a mock execution surface whose launch fails
        input_view, weight, bias, result_gradient = _valid_operands()
        published: list[object] = []
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(
            dense_module,
            "_load_kernel_module",
            lambda: _kernel_module(OSError("simulated launch failure")),
        )
        replay_default_tiles(monkeypatch)
        monkeypatch.setattr(
            torch_backend,
            "admit_contiguous_tensor",
            _publication_recorder(published),
        )

        # When: the selected wrapper reaches its first project-kernel launch
        error = _capture_kernel_error(
            lambda: (
                dense_forward(input_view, weight, bias)
                if operation == "forward"
                else dense_backward(input_view, weight, result_gradient)
            )
        )

        # Then: launch failure is typed and no private output crosses the publication boundary
        assert error.code is KernelErrorCode.KERNEL_EXECUTION_FAILED
        assert isinstance(error.__cause__, OSError)
        assert published == []


class WhenDenseFiniteFlagIsRead:
    def should_return_normally_when_the_complete_launch_reports_finite(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Given: a completed launch whose control flag remains clear
        monkeypatch.setattr(torch_backend, "read_control_flag", lambda _flag: 0)

        # When: the standalone validation leaf checks the completed private results
        completed = False
        require_finite_or_defer(object(), None, "dense_forward")
        completed = True

        # Then: the finite branch returns without manufacturing an error
        assert completed

    @pytest.mark.parametrize(
        "operation",
        [
            pytest.param("forward", id="dense-forward"),
            pytest.param("backward", id="dense-backward"),
        ],
    )
    def should_refuse_atomically_when_any_private_result_is_nonfinite(
        self,
        monkeypatch: pytest.MonkeyPatch,
        operation: str,
    ) -> None:
        # Given: successful mock launches whose aggregate nonfinite flag is set
        input_view, weight, bias, result_gradient = _valid_operands()
        published: list[object] = []
        monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
        monkeypatch.setattr(dense_module, "_load_kernel_module", _kernel_module)
        monkeypatch.setattr(torch_backend, "read_control_flag", lambda _flag: 1)
        replay_default_tiles(monkeypatch)
        monkeypatch.setattr(
            torch_backend,
            "admit_contiguous_tensor",
            _publication_recorder(published),
        )

        # When: the selected wrapper validates its complete private output set
        error = _capture_kernel_error(
            lambda: (
                dense_forward(input_view, weight, bias)
                if operation == "forward"
                else dense_backward(input_view, weight, result_gradient)
            )
        )

        # Then: NONFINITE_RESULT maps to the stable strict refusal before any output publication
        assert error.code is KernelErrorCode.NONFINITE
        assert published == []


@pytest.mark.rocm
class WhenAdversarialDenseValuesExecuteOnTriton:
    @pytest.mark.parametrize(
        "case",
        [
            pytest.param("nan-input", id="nan-input"),
            pytest.param("infinite-bias", id="infinite-bias"),
            pytest.param("finite-accumulation-overflow", id="finite-accumulation-overflow"),
        ],
    )
    def should_refuse_forward_nonfinite_results_without_publication(self, case: str) -> None:
        # Given: one executable device and a NaN, infinity, or finite-overflow adversary
        device = require_gpu()
        input_value = float("nan") if case == "nan-input" else 1.0
        weight_value = 1.0
        bias_value = float("inf") if case == "infinite-bias" else 0.0
        if case == "finite-accumulation-overflow":
            input_value = float(torch.finfo(torch.float32).max)
            weight_value = 2.0
        input_view = _view([[input_value]], device=device)
        weight = _view([[weight_value]], device=device)
        bias = _view([bias_value], device=device)

        # When: dense forward completes its private Triton stores and finite check
        error = _capture_kernel_error(lambda: dense_forward(input_view, weight, bias))

        # Then: NONFINITE_RESULT is refused before a DenseForwardResult becomes observable
        assert error.code is KernelErrorCode.NONFINITE

    @pytest.mark.parametrize(
        "case",
        [
            pytest.param("nan-gradient", id="nan-gradient"),
            pytest.param("infinite-weight", id="infinite-weight"),
            pytest.param("finite-gradient-overflow", id="finite-gradient-overflow"),
        ],
    )
    def should_refuse_backward_nonfinite_results_without_publication(self, case: str) -> None:
        # Given: one executable device and a NaN, infinity, or finite-overflow gradient adversary
        device = require_gpu()
        input_value = 1.0
        weight_value = float("inf") if case == "infinite-weight" else 1.0
        gradient_value = float("nan") if case == "nan-gradient" else 1.0
        if case == "finite-gradient-overflow":
            input_value = 2.0
            weight_value = 2.0
            gradient_value = float(torch.finfo(torch.float32).max)
        input_view = _view([[input_value]], device=device)
        weight = _view([[weight_value]], device=device)
        result_gradient = _view([[gradient_value]], device=device)

        # When: all three private backward outputs reach their aggregate finite check
        error = _capture_kernel_error(lambda: dense_backward(input_view, weight, result_gradient))

        # Then: NONFINITE_RESULT is refused before any DenseBackwardResult becomes observable
        assert error.code is KernelErrorCode.NONFINITE
