"""Backend-owned provider for the stdlib-only dtypes tensor-conversion port."""

from __future__ import annotations

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.compile_policy import STRICT_ENABLE_FP_FUSION
from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.data_type.errors import (
    DataTypeBindingAuthenticationError,
    DataTypeError,
    NonFiniteError,
)
from kamerton_triton.data_type.layout import TensorViewError

from .. import _launch_support as launch
from ..errors import KernelError
from . import _dtype_conversion_support as support


def convert_binary64_tensor(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> TensorView:
    """Execute one exact direct-RNE fp64 route without exposing the provider callback."""

    _require_route(source, destination_dtype)
    try:
        element_count = source.descriptor.element_count
        kernel_module = support.load_kernel_module()
        tensors = support.allocate_private_tensors(source, destination_dtype)
        _launch(
            kernel_module,
            source,
            destination_dtype,
            element_count,
            tensors,
        )
        if torch_backend.read_control_flag(tensors.nonfinite_flag) != 0:
            raise NonFiniteError(
                "tensor conversion produced or consumed a nonfinite value",
                destination_dtype,
            )
        destination = torch_backend.admit_contiguous_tensor(tensors.result)
    except DataTypeError:
        raise
    except (
        KernelError,
        TensorViewError,
        MemoryError,
        OverflowError,
        RuntimeError,
        ValueError,
    ) as error:
        raise DataTypeError(
            f"project-owned Triton tensor conversion refused: {error}",
            destination_dtype,
        ) from error
    _require_fresh_destination(source, destination, destination_dtype)
    return destination


def _require_route(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> None:
    if type(source) is not TensorView:
        raise DataTypeError(
            "tensor-conversion source must remain an exact TensorView",
            ElementDataType.FP64,
        )
    if destination_dtype not in (ElementDataType.FP32, ElementDataType.BF16):
        raise DataTypeError(
            "tensor-conversion destination has no authenticated direct route",
            ElementDataType.FP64,
        )
    try:
        torch_backend.reauthenticate_view(source)
    except TensorViewError as error:
        raise DataTypeError(
            "tensor-conversion source no longer matches its admitted view",
            ElementDataType.FP64,
        ) from error
    if source.descriptor.element_dtype is not ElementDataType.FP64:
        raise DataTypeBindingAuthenticationError(
            "tensor-conversion source dtype does not match authenticated authority"
        )
    if torch_backend.requires_grad(source):
        raise DataTypeError(
            "tensor conversion cannot delegate differentiation to Torch autograd",
            ElementDataType.FP64,
        )
    if not torch_backend.has_executable_gpu_device(source):
        raise DataTypeError(
            "tensor conversion requires an executable CUDA/ROCm Triton device",
            ElementDataType.FP64,
        )


def _launch(
    kernel_module: support.DTypeConversionKernelModule,
    source: TensorView,
    destination_dtype: ElementDataType,
    element_count: int,
    tensors: support.PrivateConversionTensors,
) -> None:
    descriptor = source.descriptor
    destination_bits = torch_backend.unsigned_storage_view(
        tensors.result,
        destination_dtype,
    )
    kernel_module._clear_flag_kernel[(1,)](
        tensors.nonfinite_flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION
    )
    kernel_module._tensor_conversion_kernel[launch.launch_grid(element_count)](
        torch_backend._kernel_storage_tensor(source),
        destination_bits,
        tensors.nonfinite_flag,
        tensors.source_layout,
        element_count,
        destination_dtype is ElementDataType.BF16,
        descriptor.storage_offset_elements,
        descriptor.rank,
        block_size=launch.POINTWISE_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )


def _require_fresh_destination(
    source: TensorView,
    destination: TensorView,
    destination_dtype: ElementDataType,
) -> None:
    if destination.descriptor.storage_identity == source.descriptor.storage_identity:
        raise DataTypeError(
            "tensor-conversion provider reused the borrowed source allocation",
            destination_dtype,
        )
