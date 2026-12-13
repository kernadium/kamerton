"""Shared fake-device and independent scalar helpers for MSE tests."""

from __future__ import annotations

import struct
from collections.abc import Callable

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels import KernelError, KernelExecutionScope
from kamerton_triton.kernels.mean_squared_error import _mean_squared_error_support as support
from tests.kernels.kernel_launch_test_support import FakeKernel

GENERATION = "5" * 64


def scope(batch_identity: str = "mean_squared_error_batch") -> KernelExecutionScope:
    return KernelExecutionScope(batch_identity, GENERATION)


def offset_scalar(value: float, *, device: torch.device | None = None) -> TensorView:
    storage = torch.tensor([99.0, value], dtype=torch.float32, device=device)
    scalar = storage[1]
    return torch_backend.admit_tensor(scalar, NormalizedLayoutTransform.identity(0))


def capture_kernel_error(action: Callable[[], object]) -> KernelError:
    try:
        action()
    except KernelError as error:
        return error
    raise AssertionError("expected mean-squared-error execution to fail")


class FakeMeanSquaredErrorModule:
    def __init__(
        self,
        *,
        fail_operation: str | None = None,
        nonfinite_operation: str | None = None,
    ) -> None:
        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def execute(
            operation: str,
            arguments: tuple[object, ...],
            output_index: int,
            flag_index: int,
            value: float,
        ) -> None:
            if fail_operation == operation:
                raise RuntimeError("synthetic launch failure")
            output = arguments[output_index]
            flag = arguments[flag_index]
            assert isinstance(output, torch.Tensor)
            assert isinstance(flag, torch.Tensor)
            output.fill_(value)
            if nonfinite_operation == operation:
                flag.fill_(1)

        def partial(*arguments: object, **_keywords: object) -> None:
            execute("forward_partial", arguments, 2, 3, 1.0)

        def finalize(*arguments: object, **_keywords: object) -> None:
            execute("forward_finalize", arguments, 1, 2, 0.5)

        def backward(*arguments: object, **_keywords: object) -> None:
            execute("backward", arguments, 3, 4, 0.25)

        self._clear_flag_kernel = FakeKernel(clear)
        self._mean_squared_error_partial_kernel = FakeKernel(partial)
        self._mean_squared_error_finalize_kernel = FakeKernel(finalize)
        self._mean_squared_error_backward_kernel = FakeKernel(backward)


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeMeanSquaredErrorModule | None = None,
) -> FakeMeanSquaredErrorModule:
    selected = module or FakeMeanSquaredErrorModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def fp32(value: float) -> float:
    """Round one independent scalar operation result to IEEE binary32."""

    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def bf16(value: float) -> float:
    """Round finite binary32 to bfloat16 with round-to-nearest-even."""

    bits = struct.unpack("<I", struct.pack("<f", fp32(value)))[0]
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return float(struct.unpack("<f", struct.pack("<I", rounded & 0xFFFF0000))[0])


def scalar_forward_reference(
    prediction: list[float],
    target: list[float],
    *,
    use_bfloat16_storage: bool,
) -> float:
    """Evaluate the governed per-operation fp32 route in logical row-major order."""

    store = bf16 if use_bfloat16_storage else fp32
    squared_error_sum = fp32(0.0)
    for prediction_value, target_value in zip(prediction, target, strict=True):
        difference = fp32(store(prediction_value) - store(target_value))
        squared_error = fp32(difference * difference)
        squared_error_sum = fp32(squared_error_sum + squared_error)
    return fp32(squared_error_sum / fp32(float(len(prediction))))


def scalar_backward_reference(
    prediction: list[float],
    target: list[float],
    loss_gradient: float,
    *,
    use_bfloat16_storage: bool,
) -> list[float]:
    """Evaluate each governed fp32 derivative step and its destination store."""

    load = bf16 if use_bfloat16_storage else fp32
    destination_store = bf16 if use_bfloat16_storage else fp32
    denominator = fp32(float(len(prediction)))
    upstream = fp32(loss_gradient)
    result: list[float] = []
    for prediction_value, target_value in zip(prediction, target, strict=True):
        difference = fp32(load(prediction_value) - load(target_value))
        numerator = fp32(fp32(2.0) * difference)
        local_gradient = fp32(numerator / denominator)
        result.append(destination_store(fp32(local_gradient * upstream)))
    return result
