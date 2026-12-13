"""Typed allocation and launch boundary for Triton dtype conversion."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import (
    ElementDataType,
    TensorView,
    TensorViewClass,
    TensorViewError,
)

from .. import _launch_support as launch
from .._launch_support import DirectExecutionResult
from .._nonfinite import (
    NonfinitePhase,
    initialize_nonfinite_flag,
    require_finite_or_defer,
)
from ..errors import KernelError, KernelErrorCode
from . import _dtype_conversion_support as support


@dataclass(frozen=True, slots=True)
class DTypeConversionResult(DirectExecutionResult):
    """One fresh canonical result plus exact direct-route observations."""

    result: TensorView
    source_view_class: TensorViewClass
    source_dtype: ElementDataType
    destination_dtype: ElementDataType


def dtype_conversion(
    source: TensorView,
    destination_dtype: ElementDataType,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> DTypeConversionResult:
    """Convert one generic admitted layout through the closed fp32/bf16 route matrix."""

    support.require_destination_dtype(destination_dtype)
    support.require_source(source)
    support.require_source_route(source, destination_dtype)
    launch.require_device_route((source,), "dtype_conversion")
    element_count = support.require_extent(source.descriptor.shape_dimensions)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(source, destination_dtype, _finite_phase)
    _launch(kernel_module, source, destination_dtype, element_count, tensors)
    result = torch_backend.admit_contiguous_tensor(tensors.result)
    # Fresh result ownership holds even when source and destination dtypes match.
    launch.require_fresh_outputs((source,), (result,), "dtype_conversion")
    return DTypeConversionResult(
        result,
        source.view_class,
        source.descriptor.element_dtype,
        destination_dtype,
    )


def _launch(
    kernel_module: support.DTypeConversionKernelModule,
    source: TensorView,
    destination_dtype: ElementDataType,
    element_count: int,
    tensors: support.PrivateConversionTensors,
) -> None:
    descriptor = source.descriptor
    finite_phase = tensors.finite_phase
    try:
        initialize_nonfinite_flag(kernel_module, tensors.nonfinite_flag, finite_phase)
        kernel_module._dtype_conversion_kernel[launch.launch_grid(element_count)](
            torch_backend._kernel_storage_tensor(source),
            tensors.result,
            tensors.nonfinite_flag,
            tensors.source_layout,
            element_count,
            destination_dtype is ElementDataType.BF16,
            descriptor.storage_offset_elements,
            descriptor.rank,
            block_size=launch.POINTWISE_BLOCK_SIZE,
            enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        )
        require_finite_or_defer(
            tensors.nonfinite_flag,
            finite_phase,
            "dtype_conversion",
        )
    except KernelError:
        raise
    except TensorViewError as error:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW,
            "dtype_conversion source cannot expose its admitted storage view",
        ) from error
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"Triton dtype_conversion launch failed: {error}",
        ) from error
