"""Shared fake-device and independent scalar helpers for softmax loss tests."""

from __future__ import annotations

import math
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import KernelError, KernelExecutionScope
from kamerton_triton.kernels.softmax_cross_entropy import _softmax_cross_entropy_support as support
from tests.kernels.kernel_launch_test_support import FakeKernel
from tests.kernels.mean_squared_error.mean_squared_error_test_support import bf16, fp32

GENERATION = "7" * 64


def scope(batch_identity: str = "softmax_cross_entropy_batch") -> KernelExecutionScope:
    return KernelExecutionScope(batch_identity, GENERATION)


def offset_scalar(value: float, *, device: torch.device | None = None) -> TensorView:
    storage = torch.tensor([99.0, value], dtype=torch.float32, device=device)
    return torch_backend.admit_tensor(
        storage[1],
        NormalizedLayoutTransform.identity(0),
    )


def capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected softmax-cross-entropy execution to fail")


def generated_logits(batch_size: int, output_width: int) -> list[list[float]]:
    """Return deterministic moderate-range logits for awkward-width device cases."""

    return [
        [
            ((batch_index * output_width + column_index) * 17 % 41 - 20) / 7.0
            for column_index in range(output_width)
        ]
        for batch_index in range(batch_size)
    ]


def flatten_rows(rows: list[list[float]]) -> list[float]:
    """Flatten logical row-major values for TensorView fixture construction."""

    return [value for row in rows for value in row]


class FakeSoftmaxCrossEntropyModule:
    """Record launch order and expose private-failure seams without doing numerics."""

    def __init__(
        self,
        *,
        fail_operation: str | None = None,
        nonfinite_operation: str | None = None,
        invalid_class: bool = False,
    ) -> None:
        self.operations: list[str] = []
        self._fail_operation = fail_operation
        self._nonfinite_operation = nonfinite_operation
        self._invalid_class = invalid_class
        self._clear_flag_kernel = FakeKernel(self._clear)
        self._validate_class_index_kernel = FakeKernel(self._validate)
        self._softmax_cross_entropy_forward_row_kernel = FakeKernel(self._forward_row)
        self._softmax_cross_entropy_loss_finalize_kernel = FakeKernel(self._loss_finalize)
        self._softmax_cross_entropy_backward_kernel = FakeKernel(self._backward)

    def _clear(self, flag: torch.Tensor) -> None:
        self.operations.append("clear")
        flag.fill_(0)

    def _reject_if_requested(self, operation: str) -> None:
        self.operations.append(operation)
        if self._fail_operation == operation:
            raise RuntimeError(f"synthetic {operation} launch failure")

    def _validate(self, *arguments: object) -> None:
        self._reject_if_requested("class_validation")
        flag = arguments[1]
        assert isinstance(flag, torch.Tensor)
        if self._invalid_class:
            flag.fill_(1)

    def _forward_row(self, *arguments: object, retain_probability: bool) -> None:
        self._reject_if_requested("forward_row")
        probability = arguments[2]
        row_losses = arguments[3]
        flag = arguments[4]
        assert isinstance(row_losses, torch.Tensor)
        assert isinstance(flag, torch.Tensor)
        if retain_probability:
            assert isinstance(probability, torch.Tensor)
            probability.fill_(0.25)
        else:
            assert probability is None
        row_losses.fill_(1.0)
        if self._nonfinite_operation == "forward_row":
            flag.fill_(1)

    def _loss_finalize(self, *arguments: object) -> None:
        self._reject_if_requested("loss_finalize")
        loss = arguments[1]
        flag = arguments[2]
        assert isinstance(loss, torch.Tensor)
        assert isinstance(flag, torch.Tensor)
        loss.fill_(0.5)
        if self._nonfinite_operation == "loss_finalize":
            flag.fill_(1)

    def _backward(self, *arguments: object) -> None:
        self._reject_if_requested("backward")
        gradient = arguments[3]
        flag = arguments[4]
        assert isinstance(gradient, torch.Tensor)
        assert isinstance(flag, torch.Tensor)
        gradient.fill_(0.125)
        if self._nonfinite_operation == "backward":
            flag.fill_(1)


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeSoftmaxCrossEntropyModule | None = None,
) -> FakeSoftmaxCrossEntropyModule:
    selected = module or FakeSoftmaxCrossEntropyModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def scalar_forward_reference(
    logits: list[list[float]],
    class_indices: list[int],
    *,
    use_bfloat16_storage: bool,
) -> tuple[float, list[list[float]]]:
    """Evaluate stable ascending-order fp32 softmax and declared stores."""

    load = bf16 if use_bfloat16_storage else fp32
    row_losses: list[float] = []
    stored_probabilities: list[list[float]] = []
    for row, class_index in zip(logits, class_indices, strict=True):
        loaded = [load(value) for value in row]
        row_maximum = max(loaded)
        denominator = fp32(0.0)
        exponentials: list[float] = []
        for logit in loaded:
            shifted = fp32(logit - row_maximum)
            exponential = fp32(math.exp(shifted))
            denominator = fp32(denominator + exponential)
            exponentials.append(exponential)
        stored_probabilities.append(
            [fp32(exponential / denominator) for exponential in exponentials]
        )
        log_denominator = fp32(math.log(denominator))
        target_difference = fp32(row_maximum - loaded[class_index])
        row_losses.append(fp32(log_denominator + target_difference))
    loss_sum = fp32(0.0)
    for row_loss in row_losses:
        loss_sum = fp32(loss_sum + row_loss)
    return fp32(loss_sum / fp32(float(len(row_losses)))), stored_probabilities


def scalar_backward_reference(
    stored_probabilities: list[list[float]],
    class_indices: list[int],
    loss_gradient: float,
    *,
    use_bfloat16_storage: bool,
) -> list[list[float]]:
    """Evaluate subtraction, mean, upstream scaling, and destination stores."""

    store = bf16 if use_bfloat16_storage else fp32
    batch_size = fp32(float(len(stored_probabilities)))
    upstream = fp32(loss_gradient)
    result: list[list[float]] = []
    for row_index, probability_row in enumerate(stored_probabilities):
        gradient_row: list[float] = []
        for column_index, probability in enumerate(probability_row):
            one_hot = fp32(1.0 if column_index == class_indices[row_index] else 0.0)
            difference = fp32(fp32(probability) - one_hot)
            mean_gradient = fp32(difference / batch_size)
            gradient_row.append(store(fp32(mean_gradient * upstream)))
        result.append(gradient_row)
    return result
