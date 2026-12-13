"""Torch runtime adapter: route-device selection, runtime identity, device attributes, probes.

The engine owns the capability evidence and its observation rules; this adapter performs the
physical side of the engine-owned ``CapabilityProbeOperations`` port: probe allocation, the strict
kernel launches, device synchronization and exact zero-result readback.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from kamerton_triton.data_type import ElementDataType, TensorView
from kamerton_triton.engine.capability.capability_probe import (
    CapabilityProofUnavailableError,
    CapabilityRuntimeDeviceProperties,
    CapabilityStorageWitnessMismatchError,
)
from kamerton_triton.kernels import _launch_support as launch_support
from kamerton_triton.kernels.activation import _activation_support as activation_support
from kamerton_triton.kernels.matrix import (
    _matrix_multiplication_support as matrix_support,
)

from . import torch_backend
from .compile_policy import STRICT_ENABLE_FP_FUSION


class CapabilityDeviceUnavailableError(RuntimeError):
    """Only explicit missing route/device/target observations, never runtime failures."""


def is_allocation_failure(error: BaseException) -> bool:
    """Recognize the runtime's actual host/device allocation exception types."""
    return isinstance(error, (MemoryError, torch.OutOfMemoryError))


def select_route_device_anchor() -> TensorView:
    """Select the existing hip_gpu0 route without a CPU or alternate-provider fallback."""

    if torch.version.hip is None or not torch.cuda.is_available():
        raise CapabilityDeviceUnavailableError("the selected ROCm device is unavailable")
    return torch_backend.admit_contiguous_tensor(
        torch.empty((1,), dtype=torch.float32, device="cuda:0", requires_grad=False)
    )


def runtime_versions() -> tuple[str, str | None]:
    """Return the executing Torch build and its HIP runtime version exactly as exposed."""

    hip = torch.version.hip
    return str(torch.__version__), hip if type(hip) is str and hip else None


def materialization_device_capacity(view: TensorView) -> tuple[int, bool] | None:
    """runtime_query of total device capacity/shared-host domain, never free bytes."""
    try:
        tensor = torch_backend.logical_tensor(view)
        if tensor.device.type != "cuda":
            return None
        properties = torch.cuda.get_device_properties(tensor.device)
        return int(properties.total_memory), bool(properties.is_integrated)
    except (AttributeError, RuntimeError, ValueError, AssertionError):
        return None


def observe_capability_runtime_device(view: TensorView) -> CapabilityRuntimeDeviceProperties:
    """Query only attributes exposed by the runtime for the exact authenticated GPU binding."""

    torch_backend.reauthenticate_view(view)
    if not torch_backend.has_executable_gpu_device(view):
        raise CapabilityDeviceUnavailableError(
            "capability observation requires an executable GPU device"
        )
    tensor = torch_backend.logical_tensor(view)
    properties: object = torch.cuda.get_device_properties(tensor.device)
    target_identity_value = getattr(properties, "gcnArchName", None)
    if type(target_identity_value) is not str or not target_identity_value:
        raise CapabilityDeviceUnavailableError(
            "the selected runtime did not expose its exact target identity token"
        )
    return CapabilityRuntimeDeviceProperties(
        target_identity_value,
        _optional_positive_runtime_integer(properties, "multi_processor_count"),
        _optional_positive_runtime_integer(properties, "warp_size"),
        _optional_positive_runtime_integer(properties, "shared_memory_per_block"),
        _optional_positive_runtime_integer(properties, "L2_cache_size"),
        _optional_positive_runtime_integer(properties, "L1_cache_size"),
        _optional_positive_runtime_integer(properties, "LLC_cache_size"),
        _optional_positive_runtime_integer(properties, "L1_cache_line_size"),
        _optional_positive_runtime_integer(properties, "L2_cache_line_size"),
        _optional_positive_runtime_integer(properties, "LLC_cache_line_size"),
    )


def synchronize_device(view: TensorView) -> None:
    """Synchronize only the exact authenticated device selected by an engine probe."""

    torch_backend.reauthenticate_view(view)
    if not torch_backend.has_executable_gpu_device(view):
        raise RuntimeError("device synchronization requires an executable GPU device")
    torch.cuda.synchronize(torch_backend.logical_tensor(view).device)


def _optional_positive_runtime_integer(properties: object, name: str) -> int | None:
    value = getattr(properties, name, None)
    return value if type(value) is int and value > 0 else None


def execute_vector_probe(device_anchor: TensorView, dtype: ElementDataType) -> object:
    """Launch the vector (SiLU) probe, verify its exact zero result, return the compiled kernel."""

    source = _zeroed_view(device_anchor, (1,), dtype, activation_support.load_kernel_module())
    module = activation_support.load_kernel_module()
    result = torch_backend.allocate_tensor(source, (1,), dtype)
    flag = torch_backend.allocate_control_flag(source)
    layout = torch_backend.bind_index_metadata(source, (1, 1))
    module._clear_flag_kernel[(1,)](flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
    compiled = module._silu_forward_kernel[(1,)](
        torch_backend._kernel_storage_tensor(source),
        result,
        flag,
        layout,
        1,
        dtype is ElementDataType.BF16,
        0,
        1,
        block_size=launch_support.POINTWISE_BLOCK_SIZE,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
    )
    synchronize_device(device_anchor)
    _require_zero_result(result, flag, compiled)
    return compiled


def execute_gemm_probe(device_anchor: TensorView, dtype: ElementDataType) -> object:
    """Launch the 1x1 GEMM probe, verify its zero result, return the compiled kernel.

    The probe runs the product kernel's documented default tile, never a tuned one, so a capability
    query needs no tuning step and its evidence does not change when tuning does.
    """

    module = matrix_support.load_kernel_module()
    left = _zeroed_view(device_anchor, (1, 1), dtype, module)
    right = _zeroed_view(device_anchor, (1, 1), dtype, module)
    result = torch_backend.allocate_tensor(left, (1, 1), dtype)
    flag = torch_backend.allocate_control_flag(left)
    module._clear_flag_kernel[(1,)](flag, enable_fp_fusion=STRICT_ENABLE_FP_FUSION)
    # Arguments: operands, no bias, result, flag; 1x1x1 extents; offsets and unit strides.
    compiled = module._strided_matrix_product_kernel[(1, 1)](
        torch_backend._kernel_storage_tensor(left),
        torch_backend._kernel_storage_tensor(right),
        result,
        result,
        flag,
        1,
        1,
        1,
        0,
        1,
        1,
        0,
        1,
        1,
        0,
        0,
        has_bias=False,
        result_is_bfloat16=dtype is ElementDataType.BF16,
        enable_fp_fusion=STRICT_ENABLE_FP_FUSION,
        **module.DEFAULT_TILE,
    )
    synchronize_device(device_anchor)
    _require_zero_result(result, flag, compiled)
    return compiled


def _zeroed_view(
    device_anchor: TensorView,
    shape: tuple[int, ...],
    dtype: ElementDataType,
    kernel_module: activation_support.ActivationKernelModule
    | matrix_support.MatrixMultiplicationKernelModule,
) -> TensorView:
    tensor = torch_backend.allocate_tensor(device_anchor, shape, dtype)
    view = torch_backend.admit_contiguous_tensor(tensor)
    kernel_module._clear_flag_kernel[(1,)](
        torch_backend._kernel_storage_tensor(view), enable_fp_fusion=STRICT_ENABLE_FP_FUSION
    )
    return view


def _require_zero_result(result: object, flag: object, compiled_kernel: object) -> None:
    observed_flag = torch_backend.read_control_flag(flag)
    view = torch_backend.admit_contiguous_tensor(result)
    words = tuple(torch_backend.iter_tensor_payload_bits(view))
    if words != (0,) or observed_flag != 0:
        raise CapabilityStorageWitnessMismatchError(compiled_kernel, words, observed_flag)


def _triton_proof_error_types() -> tuple[type[Exception], type[Exception], type[Exception]]:
    """Resolve actual optional SDK error classes lazily, never at CPU-only import time."""
    from triton.compiler.errors import CompilationError, CompileTimeAssertionFailure
    from triton.runtime.errors import OutOfResources

    return (
        CompilationError,
        OutOfResources,
        CompileTimeAssertionFailure,
    )


def _named_proof_unavailable(error: Exception) -> bool:
    if isinstance(error, torch.AcceleratorError):
        return True
    if not any(base.__module__.startswith("triton.") for base in type(error).__mro__):
        return False
    compilation, resources, assertion = _triton_proof_error_types()
    return isinstance(error, (compilation, resources)) and not (
        isinstance(error, assertion) or isinstance(error.__cause__, (TypeError, AssertionError))
    )


def _execute_optional_probe(
    operation: Callable[[TensorView, ElementDataType], object],
    anchor: TensorView,
    dtype: ElementDataType,
) -> object:
    try:
        return operation(anchor, dtype)
    except Exception as error:
        if not is_allocation_failure(error) and _named_proof_unavailable(error):
            raise CapabilityProofUnavailableError(error) from error
        raise


class TorchCapabilityProbeOperations:
    """Serve the engine-owned capability probe port from this adapter, looked up at every call."""

    __slots__ = ()

    def reauthenticate_view(self, view: TensorView) -> None:
        torch_backend.reauthenticate_view(view)

    def has_executable_gpu_device(self, view: TensorView) -> bool:
        return torch_backend.has_executable_gpu_device(view)

    def observe_capability_runtime_device(
        self, view: TensorView
    ) -> CapabilityRuntimeDeviceProperties:
        return observe_capability_runtime_device(view)

    def execute_vector_probe(self, device_anchor: TensorView, dtype: ElementDataType) -> object:
        return _execute_optional_probe(execute_vector_probe, device_anchor, dtype)

    def execute_gemm_probe(self, device_anchor: TensorView, dtype: ElementDataType) -> object:
        return _execute_optional_probe(execute_gemm_probe, device_anchor, dtype)


__all__ = [
    "TorchCapabilityProbeOperations",
    "execute_gemm_probe",
    "execute_vector_probe",
    "observe_capability_runtime_device",
    "runtime_versions",
    "select_route_device_anchor",
    "synchronize_device",
]
