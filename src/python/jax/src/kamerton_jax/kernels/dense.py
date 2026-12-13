"""JAX-native ARCH-001 dense forward evaluation with atomic publication."""

from __future__ import annotations

from collections.abc import Callable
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
    reauthenticate_input,
    require_direct_route,
    require_fresh_kernel_output,
)
from ._finiteness import _all_finite
from .errors import KernelError, KernelErrorCode
from .matrix import _matrix_product

_MATRIX_RANK = 2
_BIAS_RANK = 1
_optimization_barrier: Callable[[jax.Array], jax.Array] = jax.lax.optimization_barrier


@dataclass(frozen=True, slots=True)
class DenseForwardResult(DirectExecutionResult):
    """One fresh affine result plus exact direct-route observations."""

    result: TensorView
    input_view_class: TensorViewClass
    weight_view_class: TensorViewClass
    bias_view_class: TensorViewClass


def _dense_projection(
    input_tensor: jax.Array,
    weight: jax.Array,
    bias: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    # GRAPH-001 dense: result = input_tensor @ weight^T + bias, weight stored [output, input].
    # The barrier keeps the matrix product as its own store before the bias add, not fused.
    matrix_product, matrix_finite = _matrix_product(input_tensor, jnp.transpose(weight))
    stored_matrix_product = _optimization_barrier(matrix_product)
    result = stored_matrix_product + bias
    finite = (
        _all_finite(input_tensor)
        & _all_finite(weight)
        & _all_finite(bias)
        & matrix_finite
        & _all_finite(result)
    )
    return result, finite


_execute_dense_projection = compile_program(_dense_projection)


def dense_forward(
    input_tensor: TensorView,
    weight: TensorView,
    bias: TensorView,
) -> DenseForwardResult:
    """Evaluate one authenticated canonical fp32 affine projection on the route's device."""

    _require_input_contract(input_tensor, weight, bias)
    input_array = jax_backend.logical_array(input_tensor)
    weight_array = jax_backend.logical_array(weight)
    bias_array = jax_backend.logical_array(bias)
    try:
        result_array, finite_flag = _execute_dense_projection(
            input_array,
            weight_array,
            bias_array,
        )
        result_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "dense_forward encountered a nonfinite input or result",
            )
        result = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(_MATRIX_RANK),
        )
        require_fresh_kernel_output(
            (input_tensor, weight, bias),
            result,
            expected_shape=(
                input_tensor.descriptor.shape_dimensions[0],
                weight.descriptor.shape_dimensions[0],
            ),
            expected_dtype=ElementDataType.FP32,
            message="dense_forward must publish fresh fp32 storage with the affine output shape",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX dense_forward execution failed: {error}",
        ) from error
    return DenseForwardResult(
        result=result,
        input_view_class=input_tensor.view_class,
        weight_view_class=weight.view_class,
        bias_view_class=bias.view_class,
    )


def _require_input_contract(
    input_tensor: TensorView,
    weight: TensorView,
    bias: TensorView,
) -> None:
    for view, role in ((input_tensor, "input"), (weight, "weight"), (bias, "bias")):
        reauthenticate_input(view, role)
    if input_tensor.descriptor.rank != _MATRIX_RANK:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "dense input must have rank two")
    if weight.descriptor.rank != _MATRIX_RANK:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "dense weight must have rank two")
    if bias.descriptor.rank != _BIAS_RANK:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "dense bias must have rank one")
    input_width = input_tensor.descriptor.shape_dimensions[1]
    output_width, weight_input_width = weight.descriptor.shape_dimensions
    if input_width != weight_input_width or bias.descriptor.shape_dimensions != (output_width,):
        raise KernelError(
            KernelErrorCode.DIMENSION_MISMATCH,
            "dense input, [output,input] weight, and bias dimensions must agree",
        )
    require_direct_route((input_tensor, weight, bias), "dense", "inputs")
