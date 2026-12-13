"""JAX-native NUMERICS-001 dtype conversion with atomic publication."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from kamerton_python_shared.data_type.storage import TensorViewAdmission

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
    TensorViewError,
)

from ._direct_route import (
    DirectExecutionResult,
    require_fresh_kernel_output,
    require_route_device,
)
from ._finiteness import _all_finite
from .errors import KernelError, KernelErrorCode

_SUPPORTED_DESTINATIONS = frozenset((ElementDataType.FP32, ElementDataType.BF16))


@dataclass(frozen=True, slots=True)
class DTypeConversionResult(DirectExecutionResult):
    """One fresh conversion result plus exact direct-route observations."""

    result: TensorView
    source_view_class: TensorViewClass
    source_dtype: ElementDataType
    destination_dtype: ElementDataType


def _convert_to_bfloat16(source: jax.Array) -> jax.Array:
    return source.astype(jnp.bfloat16)


def _finite_conversion_result(result: jax.Array) -> jax.Array:
    return _all_finite(result)


_execute_bfloat16_conversion = compile_program(_convert_to_bfloat16)
_execute_finite_conversion_result = compile_program(_finite_conversion_result)


def dtype_conversion(
    source: TensorView,
    destination_dtype: ElementDataType,
) -> DTypeConversionResult:
    """Execute one of the three admitted fp32/bf16 conversions on the selected route's device."""

    _require_destination_dtype(destination_dtype)
    _require_source(source)
    _require_source_route(source, destination_dtype)
    _require_device_route(source)
    source_array = jax_backend.logical_array(source)
    try:
        result_array = _execute_conversion(source_array, source, destination_dtype)
        result_array.block_until_ready()
        finite_flag = _execute_finite_conversion_result(result_array)
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "dtype_conversion encountered nonfinite source or destination storage",
            )
        result = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(source.descriptor.rank),
        )
        require_fresh_kernel_output(
            (source,),
            result,
            expected_shape=source.descriptor.shape_dimensions,
            expected_dtype=destination_dtype,
            message="dtype_conversion result must be fresh with the requested dtype and shape",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX dtype_conversion execution failed: {error}",
        ) from error
    return DTypeConversionResult(
        result=result,
        source_view_class=source.view_class,
        source_dtype=source.descriptor.element_dtype,
        destination_dtype=destination_dtype,
    )


def _execute_conversion(
    source_array: jax.Array,
    source: TensorView,
    destination_dtype: ElementDataType,
) -> jax.Array:
    if source.descriptor.element_dtype is destination_dtype:
        return jax_backend.fresh_device_copy(source_array)
    converted = _execute_bfloat16_conversion(source_array)
    if not isinstance(converted, jax.Array):
        raise TypeError("JAX dtype conversion returned no framework array")
    return converted


def _require_destination_dtype(destination_dtype: ElementDataType) -> None:
    if type(destination_dtype) is not ElementDataType:
        raise TypeError("destination_dtype must be an exact ElementDataType")
    if destination_dtype not in _SUPPORTED_DESTINATIONS:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_DESTINATION_DTYPE,
            "dtype_conversion destination must be fp32 or bf16",
        )


_conversion_source_admission = TensorViewAdmission(
    TensorView,
    jax_backend.reauthenticate_view,
    TensorViewError,
    partial(KernelError, KernelErrorCode.UNSUPPORTED_VIEW),
)


def _require_source(source: TensorView) -> None:
    _conversion_source_admission.require_conversion_source(source)


def _require_source_route(source: TensorView, destination_dtype: ElementDataType) -> None:
    source_dtype = source.descriptor.element_dtype
    source_supported = source_dtype is ElementDataType.FP32 or (
        source_dtype is ElementDataType.BF16 and destination_dtype is ElementDataType.BF16
    )
    if not source_supported:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_SOURCE_DTYPE,
            "dtype_conversion source route is outside the closed three-route matrix",
        )


def _require_device_route(source: TensorView) -> None:
    if source.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW,
            "the direct JAX dtype_conversion route accepts canonical-row-major views only",
        )
    require_route_device(source, "the direct JAX dtype_conversion route")
