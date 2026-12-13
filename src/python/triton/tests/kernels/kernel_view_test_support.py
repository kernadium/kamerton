"""Admitted views, the every-view-class parametrization and bit readback shared by kernel tests.

Neutral ground for the kernel and data-type tests: it imports no runner code and no other test
package, so both test packages can use it without an import cycle.
"""

from __future__ import annotations

import importlib.util
from unittest import SkipTest

import pytest
import torch

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)


def view(
    values: object,
    *,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> TensorView:
    """Admit host values as one identity-layout view, fp32 unless another dtype is named."""

    tensor = torch.tensor(values, dtype=dtype, requires_grad=requires_grad)
    return torch_backend.admit_tensor(
        tensor,
        NormalizedLayoutTransform.identity(tensor.dim()),
    )


def rank_two_view(
    values: list[float],
    shape: tuple[int, int],
    view_class: TensorViewClass,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    """Admit one rank-two logical value matrix in a selected LAYOUT-001 class."""

    rows, columns = shape
    logical = torch.tensor(values, dtype=dtype, device=device).reshape(rows, columns)
    if view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        tensor = logical
        transform = NormalizedLayoutTransform.identity(2)
    elif view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET:
        tensor = logical.transpose(0, 1).contiguous().transpose(0, 1)
        transform = NormalizedLayoutTransform((1, 0), (1, 1))
    elif view_class is TensorViewClass.OFFSET_CONTIGUOUS:
        prefixed = torch.cat((torch.tensor([99.0], dtype=dtype, device=device), logical.flatten()))
        tensor = prefixed[1:].reshape(rows, columns)
        transform = NormalizedLayoutTransform.identity(2)
    else:
        interleaved = torch.full(
            (rows, columns * 2),
            99.0,
            dtype=dtype,
            device=device,
        )
        interleaved[:, ::2] = logical
        tensor = interleaved[:, ::2]
        transform = NormalizedLayoutTransform((0, 1), (1, 2))
    view = torch_backend.admit_tensor(tensor, transform)
    assert view.view_class is view_class
    return view


def layout_view(
    values: list[float],
    shape: tuple[int, ...],
    view_class: TensorViewClass,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    """Admit arbitrary-rank logical values in each representable LAYOUT-001 class."""

    logical = torch.tensor(values, dtype=dtype, device=device).reshape(shape)
    if view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        tensor = logical
        transform = NormalizedLayoutTransform.identity(len(shape))
    elif view_class is TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET:
        tensor = logical.transpose(0, 1).contiguous().transpose(0, 1)
        axes = list(range(len(shape)))
        axes[0], axes[1] = axes[1], axes[0]
        transform = NormalizedLayoutTransform(tuple(axes), (1,) * len(shape))
    elif view_class is TensorViewClass.OFFSET_CONTIGUOUS:
        prefix = torch.tensor([99.0], dtype=dtype, device=device)
        tensor = torch.cat((prefix, logical.flatten()))[1:].reshape(shape)
        transform = NormalizedLayoutTransform.identity(len(shape))
    else:
        expanded_shape = (*shape[:-1], shape[-1] * 2)
        expanded = torch.full(expanded_shape, 99.0, dtype=dtype, device=device)
        expanded[..., ::2] = logical
        tensor = expanded[..., ::2]
        steps = (1,) * (len(shape) - 1) + (2,)
        transform = NormalizedLayoutTransform(tuple(range(len(shape))), steps)
    admitted = torch_backend.admit_tensor(tensor, transform)
    assert admitted.view_class is view_class
    return admitted


def rank_one_view(
    values: list[float],
    view_class: TensorViewClass,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> TensorView:
    """Admit one rank-one vector in each representable LAYOUT-001 class."""

    logical = torch.tensor(values, dtype=dtype, device=device)
    if view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        tensor = logical
        transform = NormalizedLayoutTransform.identity(1)
    elif view_class is TensorViewClass.OFFSET_CONTIGUOUS:
        prefixed = torch.cat((torch.tensor([99.0], dtype=dtype, device=device), logical))
        tensor = prefixed[1:]
        transform = NormalizedLayoutTransform.identity(1)
    elif view_class is TensorViewClass.STRIDED_NONCONTIGUOUS:
        interleaved = torch.full((len(values) * 2,), 99.0, dtype=dtype, device=device)
        interleaved[::2] = logical
        tensor = interleaved[::2]
        transform = NormalizedLayoutTransform((0,), (2,))
    else:
        raise ValueError("rank-one tensors cannot encode a nonidentity axis permutation")
    view = torch_backend.admit_tensor(tensor, transform)
    assert view.view_class is view_class
    return view


def require_triton() -> None:
    """Skip honestly where the Triton package is absent (the CPU quality environment)."""

    if importlib.util.find_spec("triton") is None:
        raise SkipTest("the Triton package is required for its interpreter and compiler")


def require_gpu() -> torch.device:
    """Return an executable device or honestly skip device-route evidence."""

    if importlib.util.find_spec("triton") is None or not torch.cuda.is_available():
        raise SkipTest("an executable Torch CUDA/ROCm device and Triton runtime are required")
    return torch.device("cuda")


def logical_bits(view: TensorView) -> list[int]:
    """Return the raw bit pattern of every logical element: u16 for bf16, else u32."""

    tensor = torch_backend.logical_tensor(view).detach().cpu().contiguous()
    unsigned_dtype = (
        torch.uint16 if view.descriptor.element_dtype is ElementDataType.BF16 else torch.uint32
    )
    return [int(value) for value in tensor.view(unsigned_dtype).flatten().tolist()]


# Literal rows and ids, as the test-contract audit requires; the registry-rows guard in
# tests/runner/selftest holds them equal to TensorViewClass.
every_view_class = pytest.mark.parametrize(
    "view_class",
    (
        pytest.param(
            TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR, id="contiguous_zero_offset_row_major"
        ),
        pytest.param(
            TensorViewClass.TRANSPOSED_OR_PERMUTED_ZERO_OFFSET,
            id="transposed_or_permuted_zero_offset",
        ),
        pytest.param(TensorViewClass.OFFSET_CONTIGUOUS, id="offset_contiguous"),
        pytest.param(TensorViewClass.STRIDED_NONCONTIGUOUS, id="strided_noncontiguous"),
    ),
)
