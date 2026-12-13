"""Shared fake-device and independent bit references for dtype-conversion tests."""

from __future__ import annotations

import struct

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import NormalizedLayoutTransform, TensorView
from kamerton_triton.kernels.conversion import _dtype_conversion_support as support
from tests.kernels.kernel_launch_test_support import FakeKernel


class FakeDTypeConversionModule:
    """Record the typed launch ABI while keeping numerical work outside production."""

    def __init__(self, *, fail: bool = False, nonfinite: bool = False) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def convert(*arguments: object, **keywords: object) -> None:
            self.calls.append((arguments, keywords))
            if fail:
                raise RuntimeError("synthetic dtype-conversion launch failure")
            result = arguments[1]
            flag = arguments[2]
            assert isinstance(result, torch.Tensor)
            assert isinstance(flag, torch.Tensor)
            result.fill_(0.25)
            if nonfinite:
                flag.fill_(1)

        self._clear_flag_kernel = FakeKernel(clear)
        self._dtype_conversion_kernel = FakeKernel(convert)


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeDTypeConversionModule | None = None,
) -> FakeDTypeConversionModule:
    """Expose only the device predicates and project-owned module under test."""

    selected = module or FakeDTypeConversionModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def contiguous_view(
    values: object,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
    requires_grad: bool = False,
) -> TensorView:
    """Admit one canonical source at any rank from zero through eight."""

    tensor = torch.tensor(
        values,
        dtype=dtype,
        device=device,
        requires_grad=requires_grad,
    ).reshape(shape)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(len(shape)),
    )


def fp32_bits(value: float) -> int:
    """Return independent IEEE binary32 bits for one Python scalar."""

    return int(struct.unpack("<I", struct.pack("<f", value))[0])


def bfloat16_bits(value: float) -> int:
    """Round finite binary32 to bfloat16 using round-to-nearest-even."""

    bits = fp32_bits(value)
    rounded = bits + 0x7FFF + ((bits >> 16) & 1)
    return (rounded >> 16) & 0xFFFF


def expected_bits(values: list[float], *, destination_is_bfloat16: bool) -> list[int]:
    """Evaluate one exact independent scalar conversion route."""

    converter = bfloat16_bits if destination_is_bfloat16 else fp32_bits
    return [converter(value) for value in values]
