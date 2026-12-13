"""JAX device implementation of the data-type operation port."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp

from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.data_type import (
    DataTypeError,
    DataTypeErrorCode,
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
    TensorViewError,
)

from .execution_device import selected_execution_device


def _convert_fp64_to_fp32(source: jax.Array) -> jax.Array:
    return source.astype(jnp.float32)


def _convert_fp64_to_bfloat16(source: jax.Array) -> jax.Array:
    return source.astype(jnp.bfloat16)


def _conversion_finite(source: jax.Array, destination: jax.Array) -> jax.Array:
    return jnp.logical_and(jnp.all(jnp.isfinite(source)), jnp.all(jnp.isfinite(destination)))


def _finite(source: jax.Array) -> jax.Array:
    return jnp.all(jnp.isfinite(source))


_execute_fp32_conversion = compile_program(_convert_fp64_to_fp32)
_execute_bfloat16_conversion = compile_program(_convert_fp64_to_bfloat16)
_execute_conversion_finite = compile_program(_conversion_finite)
_execute_finite = compile_program(_finite)


def _read_finite_status(status: jax.Array, element_dtype: ElementDataType) -> None:
    if not bool(jax.device_get(status)):
        raise DataTypeError(
            DataTypeErrorCode.NONFINITE,
            "dtype operation encountered nonfinite source or destination storage",
            element_dtype,
        )


@dataclass(frozen=True, slots=True)
class TensorViewBackendFunctions:
    """Exact JAX TensorView adapter functions consumed by dtype operations."""

    reauthenticate_view: Callable[[TensorView], None]
    logical_array: Callable[[TensorView], jax.Array]
    is_rank_two_transpose: Callable[[TensorView], bool]
    is_route_device: Callable[[TensorView], bool]
    admit_array: Callable[[object, NormalizedLayoutTransform], TensorView]
    same_device: Callable[[TensorView, TensorView], bool]


@dataclass(frozen=True, slots=True)
class _JaxDataTypeOperationPort:
    """One immutable vendor adapter retained only inside authenticated views."""

    _backend: TensorViewBackendFunctions

    def _logical_array(self, source: TensorView) -> jax.Array:
        try:
            self._backend.reauthenticate_view(source)
        except (TypeError, TensorViewError) as error:
            raise DataTypeError(
                DataTypeErrorCode.UNSUPPORTED_VIEW,
                "dtype operation source no longer matches its admitted view",
                source.descriptor.element_dtype,
            ) from error
        if source.view_class is TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR:
            return self._backend.logical_array(source)
        if self._backend.is_rank_two_transpose(source):
            return jnp.transpose(self._backend.logical_array(source))
        raise DataTypeError(
            DataTypeErrorCode.UNSUPPORTED_VIEW,
            "dtype operations accept canonical storage or one exact rank-two transpose",
            source.descriptor.element_dtype,
        )

    def _require_route_device(self, source: TensorView) -> None:
        if not self._backend.is_route_device(source):
            device = selected_execution_device()
            raise DataTypeError(
                DataTypeErrorCode(device.required_code),
                f"JAX tensor dtype operations require an executed {device.storage_name} device",
                source.descriptor.element_dtype,
            )

    def convert_tensor(
        self,
        source: TensorView,
        destination_dtype: ElementDataType,
    ) -> TensorView:
        self._require_route_device(source)
        source_array = self._logical_array(source)
        try:
            if destination_dtype is ElementDataType.FP32:
                destination_array = _execute_fp32_conversion(source_array)
            elif destination_dtype is ElementDataType.BF16:
                destination_array = _execute_bfloat16_conversion(source_array)
            else:
                raise DataTypeError(
                    DataTypeErrorCode.UNSUPPORTED_DESTINATION_DTYPE,
                    "JAX conversion destination must be fp32 or bf16",
                    destination_dtype,
                )
            destination_array.block_until_ready()
            finite = _execute_conversion_finite(source_array, destination_array)
            _read_finite_status(finite, destination_dtype)
            destination = self._backend.admit_array(
                destination_array,
                NormalizedLayoutTransform.identity(source.descriptor.rank),
            )
        except DataTypeError:
            raise
        except Exception as error:
            raise DataTypeError(
                DataTypeErrorCode.EXECUTION_FAILED,
                f"JAX tensor conversion failed: {error}",
                destination_dtype,
            ) from error
        if (
            not self._backend.same_device(source, destination)
            or destination.descriptor.storage_identity == source.descriptor.storage_identity
        ):
            raise DataTypeError(
                DataTypeErrorCode.OUTPUT_AUTHENTICATION_FAILED,
                "JAX tensor conversion did not return fresh same-device storage",
                destination_dtype,
            )
        return destination

    def validate_finite(self, source: TensorView) -> None:
        self._require_route_device(source)
        source_array = self._logical_array(source)
        try:
            _read_finite_status(_execute_finite(source_array), source.descriptor.element_dtype)
        except DataTypeError:
            raise
        except Exception as error:
            raise DataTypeError(
                DataTypeErrorCode.EXECUTION_FAILED,
                f"JAX finite validation failed: {error}",
                source.descriptor.element_dtype,
            ) from error


def operation_port(
    backend: TensorViewBackendFunctions,
) -> _JaxDataTypeOperationPort:
    """Bind dtype operations to the exact JAX TensorView adapter functions."""

    return _JaxDataTypeOperationPort(backend)
