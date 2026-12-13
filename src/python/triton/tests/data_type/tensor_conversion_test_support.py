"""Fake-device helpers for the authenticated dtypes tensor-conversion facade."""

from __future__ import annotations

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    convert_scalar,
)
from kamerton_triton.kernels.conversion import _dtype_conversion_support as support
from kamerton_triton.runner.data_type_binding import (
    derive_conversion_request,
    resolve_conversion_binding,
)
from tests.kernels.kernel_launch_test_support import FakeKernel


class FakeTensorConversionModule:
    """Execute independent host-side bit plumbing behind the typed launch ABI."""

    def __init__(self, *, fail: bool = False, nonfinite: bool = False) -> None:
        self.calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

        def clear(flag: torch.Tensor) -> None:
            flag.fill_(0)

        def unused(*_arguments: object, **_keywords: object) -> None:
            raise AssertionError("the logical kernel dtype route must remain separate")

        def convert(*arguments: object, **keywords: object) -> None:
            self.calls.append((arguments, keywords))
            if fail:
                raise RuntimeError("synthetic tensor-conversion launch failure")
            _convert_arguments(arguments)
            if nonfinite:
                flag = arguments[2]
                assert isinstance(flag, torch.Tensor)
                flag.fill_(1)

        self._clear_flag_kernel = FakeKernel(clear)
        self._dtype_conversion_kernel = FakeKernel(unused)
        self._tensor_conversion_kernel = FakeKernel(convert)


def _convert_arguments(arguments: tuple[object, ...]) -> None:
    source, destination, flag, metadata = arguments[:4]
    element_count, destination_is_bfloat16, source_offset, rank = arguments[4:8]
    assert isinstance(source, torch.Tensor)
    assert isinstance(destination, torch.Tensor)
    assert isinstance(flag, torch.Tensor)
    assert isinstance(metadata, torch.Tensor)
    assert isinstance(element_count, int)
    assert isinstance(destination_is_bfloat16, bool)
    assert isinstance(source_offset, int)
    assert isinstance(rank, int)
    metadata_values = [int(value) for value in metadata.tolist()]
    dimensions = metadata_values[:rank]
    strides = metadata_values[rank : 2 * rank]
    source_bits = source.view(torch.uint64)
    destination_bits = destination.reshape(-1)
    destination_dtype = ElementDataType.BF16 if destination_is_bfloat16 else ElementDataType.FP32
    for logical_index in range(element_count):
        address = _logical_address(
            logical_index,
            dimensions,
            strides,
            source_offset,
        )
        raw_source_bits = int(source_bits[address].item())
        converted = convert_scalar(raw_source_bits, destination_dtype)
        destination_bits[logical_index] = converted
        if _is_nonfinite(raw_source_bits, converted, destination_is_bfloat16):
            flag.fill_(1)


def _logical_address(
    logical_index: int,
    dimensions: list[int],
    strides: list[int],
    source_offset: int,
) -> int:
    remaining = logical_index
    address = source_offset
    for dimension, stride in zip(reversed(dimensions), reversed(strides), strict=True):
        address += (remaining % dimension) * stride
        remaining //= dimension
    return address


def _is_nonfinite(
    source_bits: int,
    destination_bits: int,
    destination_is_bfloat16: bool,
) -> bool:
    source_nonfinite = source_bits & 0x7FF0000000000000 == 0x7FF0000000000000
    exponent_mask = 0x7F80 if destination_is_bfloat16 else 0x7F800000
    return source_nonfinite or destination_bits & exponent_mask == exponent_mask


def install_fake_route(
    monkeypatch: pytest.MonkeyPatch,
    module: FakeTensorConversionModule | None = None,
) -> FakeTensorConversionModule:
    """Install only the device predicate and lazy project-owned module seam."""

    selected = module or FakeTensorConversionModule()
    monkeypatch.setattr(torch_backend, "has_executable_gpu_device", lambda _view: True)
    monkeypatch.setattr(support, "load_kernel_module", lambda: selected)
    return selected


def authenticated_conversion_binding(
    destination_dtype: ElementDataType,
) -> object:
    """Resolve the exact strict fp64 direct route used by public-boundary tests."""

    request = derive_conversion_request(
        ElementDataType.FP64,
        destination_dtype,
    )
    resolution = resolve_conversion_binding(request)
    assert resolution.refusal is None
    assert resolution.value is not None
    return resolution.value.opaque_zero_identity_conversion_binding


def view_from_fp64_bits(bits: list[int], *, device: torch.device | None = None) -> TensorView:
    tensor = torch.tensor(bits, dtype=torch.uint64, device=device).view(torch.float64)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(1),
    )
