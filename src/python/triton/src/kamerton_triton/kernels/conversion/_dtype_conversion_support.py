"""Host validation and private allocation for Triton dtype conversion."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from functools import partial
from typing import Protocol, cast

from kamerton_python_shared.data_type.storage import TensorViewAdmission

from kamerton_triton._internal import torch_backend
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewError

from .. import _launch_support as launch
from .._launch_support import LaunchableKernel, load_device_module
from .._nonfinite import NonfinitePhase, select_nonfinite_flag
from ..errors import KernelError, KernelErrorCode

_SUPPORTED_DESTINATION_DTYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))


class DTypeConversionKernelModule(Protocol):
    """Typed lazy-import surface for the dedicated conversion kernel."""

    _clear_flag_kernel: LaunchableKernel
    _dtype_conversion_kernel: LaunchableKernel
    _tensor_conversion_kernel: LaunchableKernel


@dataclass(frozen=True, slots=True)
class PrivateConversionTensors:
    """Unpublished conversion output, strict flag, and source layout metadata."""

    result: object
    nonfinite_flag: object
    source_layout: object
    finite_phase: NonfinitePhase | None


def require_destination_dtype(destination_dtype: ElementDataType) -> None:
    """Resolve the closed destination before inspecting the source route."""

    if type(destination_dtype) is not ElementDataType:
        raise TypeError("destination_dtype must be an exact ElementDataType")
    if destination_dtype not in _SUPPORTED_DESTINATION_DTYPES:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_DESTINATION_DTYPE,
            "dtype_conversion destination must be fp32 or bf16",
        )


_conversion_source_admission = TensorViewAdmission(
    TensorView,
    torch_backend.reauthenticate_view,
    TensorViewError,
    partial(KernelError, KernelErrorCode.UNSUPPORTED_VIEW),
)


def require_source(source: TensorView) -> None:
    _conversion_source_admission.require_conversion_source(source)


def require_source_route(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> None:
    """Admit the closed FP32/BF16 conversion matrix, including exact BF16 widening."""

    source_dtype = source.descriptor.element_dtype
    source_supported = source_dtype in (ElementDataType.FP32, ElementDataType.BF16)
    source_supported = source_supported and destination_dtype in (
        ElementDataType.FP32,
        ElementDataType.BF16,
    )
    if not source_supported:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_SOURCE_DTYPE,
            "dtype_conversion source route is outside the closed fp32/bf16 matrix",
        )


def require_extent(shape_dimensions: tuple[int, ...]) -> int:
    """Return the governed rank-zero-or-higher unsigned-64 element count."""

    launch.require_extent(shape_dimensions, "dtype_conversion")
    return math.prod(shape_dimensions)


def load_kernel_module() -> DTypeConversionKernelModule:
    """Lazily load project-owned device IR without weakening the import firewall."""

    return cast(
        "DTypeConversionKernelModule",
        load_device_module(
            lambda: importlib.import_module(
                "kamerton_triton.kernels.conversion._dtype_conversion_triton"
            ),
            "the Triton dtype-conversion kernel module could not load",
        ),
    )


def allocate_private_tensors(
    source: TensorView,
    destination_dtype: ElementDataType,
    finite_phase: NonfinitePhase | None = None,
) -> PrivateConversionTensors:
    """Allocate a fresh canonical result and private launch-only status/metadata."""

    descriptor = source.descriptor
    try:
        return PrivateConversionTensors(
            torch_backend.allocate_tensor(
                source,
                descriptor.shape_dimensions,
                destination_dtype,
            ),
            select_nonfinite_flag(source, finite_phase),
            _bind_layout_metadata(source),
            finite_phase,
        )
    except KernelError:
        raise
    except (MemoryError, RuntimeError) as error:
        raise KernelError(
            KernelErrorCode.OUTPUT_ALLOCATION_FAILED,
            f"fresh dtype_conversion allocation failed: {error}",
        ) from error


def _bind_layout_metadata(source: TensorView) -> object:
    descriptor = source.descriptor
    values = descriptor.shape_dimensions + descriptor.strides_elements
    if not values:
        values = (1,)
    return torch_backend.bind_index_metadata(source, values)
