"""Host validation and private allocation for Triton matrix multiplication."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView

from .. import _launch_support as launch
from .._launch_support import LaunchableKernel, load_device_module
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..dense._strided_product import StridedProductKernelModule
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_COMPUTE_DTYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))
_MATRIX_RANK = 2


class MatrixMultiplicationKernelModule(StridedProductKernelModule, Protocol):
    """Typed surface for the shared dense strided-product device IR."""

    _clear_flag_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class PrivateMatrixTensors:
    """One unpublished result and its strict aggregate status flag."""

    result: object
    nonfinite_flag: object


def require_direct_pair(left: TensorView, right: TensorView) -> None:
    """Reauthenticate two exact rank-two operands before reading their descriptors."""

    launch.require_view(left, "left")
    launch.require_view(right, "right")
    if left.descriptor.rank != _MATRIX_RANK or right.descriptor.rank != _MATRIX_RANK:
        raise KernelError(
            KernelErrorCode.RANK_MISMATCH,
            "matrix_multiplication requires two rank-two operands",
        )
    if left.descriptor.shape_dimensions[1] != right.descriptor.shape_dimensions[0]:
        raise KernelError(
            KernelErrorCode.SHARED_DIMENSION_MISMATCH,
            "matrix_multiplication shared dimensions differ",
        )


def require_compute_route(left: TensorView, right: TensorView) -> None:
    """Require one shared fp32 or bf16 compute-storage route."""

    dtype = left.descriptor.element_dtype
    if dtype not in _SUPPORTED_COMPUTE_DTYPES or right.descriptor.element_dtype is not dtype:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "matrix_multiplication requires one shared fp32 or bf16 storage route",
        )
    launch.require_device_route((left, right), "matrix_multiplication")


def require_result_extent(shape_dimensions: tuple[int, int]) -> int:
    """Return one checked unsigned-64 result element count."""

    launch.require_extent(shape_dimensions, "matrix_multiplication")
    return math.prod(shape_dimensions)


def load_kernel_module() -> MatrixMultiplicationKernelModule:
    """Load the project-owned dense strided-product IR without a parallel kernel."""

    return cast(
        "MatrixMultiplicationKernelModule",
        load_device_module(
            lambda: importlib.import_module("kamerton_triton.kernels.dense._dense_triton"),
            "the shared Triton matrix kernel module could not load",
        ),
    )


def allocate_private_tensors(
    left: TensorView,
    result_shape: tuple[int, int],
    finite_phase: NonfinitePhase | None = None,
) -> PrivateMatrixTensors:
    """Allocate a fresh canonical result and status before device execution."""

    try:
        return PrivateMatrixTensors(
            torch_backend.allocate_tensor(
                left,
                result_shape,
                left.descriptor.element_dtype,
            ),
            select_nonfinite_flag(left, finite_phase),
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh matrix_multiplication allocation failed: {error}",
        ) from error


def require_fresh(left: TensorView, right: TensorView, result: TensorView) -> None:
    """Require a result that aliases neither borrowed operand."""

    launch.require_fresh_outputs((left, right), (result,), "matrix_multiplication")
