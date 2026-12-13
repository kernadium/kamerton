"""Publication finite scan: one status read over canonical fp32/bf16 publication candidates."""

from __future__ import annotations

import importlib
from typing import Protocol, cast

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import ElementDataType, TensorView, TensorViewClass, TensorViewError

from ._launch_support import (
    POINTWISE_BLOCK_SIZE,
    LaunchableKernel,
    launch_grid,
    load_device_module,
    require_device_route,
    require_view,
)
from .errors import KernelError, KernelErrorCode

_SUPPORTED_ELEMENT_DATA_TYPES = frozenset((ElementDataType.FP32, ElementDataType.BF16))


class FiniteScanKernelModule(Protocol):
    """Typed lazy-import surface for the publication finite-scan device kernels."""

    _clear_flag_kernel: LaunchableKernel
    _scan_fp32_nonfinite_kernel: LaunchableKernel


def load_kernel_module() -> FiniteScanKernelModule:
    """Lazily import the project-owned finite-scan device IR."""

    return cast(
        "FiniteScanKernelModule",
        load_device_module(
            lambda: importlib.import_module("kamerton_triton.kernels._finite_scan_triton"),
            "the Triton finite-scan kernel module could not load",
        ),
    )


def contains_nonfinite_float(views: tuple[TensorView, ...]) -> bool:
    """Aggregate canonical FP32/BF16 publication candidates into one status read."""

    if type(views) is not tuple or not views:
        raise TypeError("publication scan requires a nonempty exact TensorView tuple")
    for view in views:
        require_view(view, "publication candidate")
        descriptor = view.descriptor
        if descriptor.element_dtype not in _SUPPORTED_ELEMENT_DATA_TYPES:
            raise KernelError(
                KernelErrorCode.DTYPE_MISMATCH,
                "publication scan requires exact fp32 or bf16 storage",
            )
        if (
            descriptor.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            or descriptor.storage_extent_elements != descriptor.element_count
        ):
            raise KernelError(
                KernelErrorCode.UNSUPPORTED_VIEW,
                "publication scan requires canonical allocation-complete storage",
            )
    require_device_route(views, "publication scan")
    kernel_module = load_kernel_module()
    try:
        nonfinite_flag = torch_backend.allocate_control_flag(views[0])
        kernel_module._clear_flag_kernel[(1,)](
            nonfinite_flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
        )
        for view in views:
            element_count = view.descriptor.element_count
            kernel_module._scan_fp32_nonfinite_kernel[launch_grid(element_count)](
                torch_backend._kernel_storage_tensor(view),
                nonfinite_flag,
                element_count,
                block_size=POINTWISE_BLOCK_SIZE,
                enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
            )
        return torch_backend.read_control_flag(nonfinite_flag) != 0
    except KernelError:
        raise
    except (MemoryError, RuntimeError, TensorViewError) as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"Triton publication finite scan failed: {error}",
        ) from error
