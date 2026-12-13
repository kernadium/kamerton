"""JAX-native GRAPH-001 residual operator with atomic publication."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from kamerton_jax._internal import jax_backend
from kamerton_jax._internal.compilation import compile_program
from kamerton_jax.data_type import (
    ElementDataType,
    NormalizedLayoutTransform,
    TensorView,
    TensorViewClass,
)

from ._direct_route import (
    DirectExecutionResult,
    require_fresh_kernel_output,
    require_route_device,
)
from ._finiteness import _all_finite
from .errors import KernelError, KernelErrorCode

_RESIDUAL_RANK = 2


@dataclass(frozen=True, slots=True)
class ResidualForwardResult(DirectExecutionResult):
    """One fresh residual stream plus direct-route observations."""

    next_residual_stream: TensorView
    residual_stream_view_class: TensorViewClass
    down_projection_view_class: TensorViewClass


def _residual_add(
    residual_stream: jax.Array,
    down_projection: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    # GRAPH-001: next_residual_stream[b,d] = residual_stream[b,d] + down_projection[b,d].
    next_residual_stream = jnp.add(residual_stream, down_projection)
    finite = _all_finite(next_residual_stream)
    return next_residual_stream, finite


_execute_residual_add = compile_program(_residual_add)


def residual_forward(
    residual_stream: TensorView,
    down_projection: TensorView,
) -> ResidualForwardResult:
    """Add two authenticated fp32 route-device views and publish one fresh result."""

    _require_input_contract(residual_stream, down_projection)
    residual_array = jax_backend.logical_array(residual_stream)
    down_array = jax_backend.logical_array(down_projection)
    try:
        result_array, finite_flag = _execute_residual_add(residual_array, down_array)
        result_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "residual_forward encountered a nonfinite input or result",
            )
        next_residual_stream = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(_RESIDUAL_RANK),
        )
        require_fresh_kernel_output(
            (residual_stream, down_projection),
            next_residual_stream,
            message="residual output must have fresh storage",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX residual_forward execution failed: {error}",
        ) from error
    return ResidualForwardResult(
        next_residual_stream=next_residual_stream,
        residual_stream_view_class=residual_stream.view_class,
        down_projection_view_class=down_projection.view_class,
    )


def _require_input_contract(residual_stream: TensorView, down_projection: TensorView) -> None:
    if type(residual_stream) is not TensorView or type(down_projection) is not TensorView:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "residual inputs must be exact authenticated TensorViews",
        )
    jax_backend.reauthenticate_view(residual_stream)
    jax_backend.reauthenticate_view(down_projection)
    if residual_stream.descriptor.rank != _RESIDUAL_RANK or (
        down_projection.descriptor.rank != _RESIDUAL_RANK
    ):
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "residual inputs must have rank two")
    if residual_stream.descriptor.shape_dimensions != down_projection.descriptor.shape_dimensions:
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "residual input dimensions must match exactly",
        )
    if (
        residual_stream.descriptor.element_dtype is not ElementDataType.FP32
        or down_projection.descriptor.element_dtype is not ElementDataType.FP32
        or residual_stream.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
        or down_projection.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
    ):
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "the direct JAX residual route accepts only canonical-row-major fp32 views",
        )
    if not jax_backend.same_device(residual_stream, down_projection):
        raise KernelError(KernelErrorCode.DEVICE_MISMATCH, "residual inputs must share one device")
    require_route_device(residual_stream, "the first direct JAX residual route")
