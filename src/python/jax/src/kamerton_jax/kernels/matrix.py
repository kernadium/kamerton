"""JAX-native ARCH-001 matrix multiplication with atomic publication."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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

_MATRIX_RANK = 2
# measured_for_named_target: on gfx1151 with JAX/ROCm 0.11.1, padding each
# bfloat16 dimension to one 16-element tile selects the backend route that
# preserves fp32 accumulation when the published result must remain fp32.
# compile_target decision for the CPU route: the one shared graph keeps this padding
# on every JAX target rather than branch for the CPU (this keeps the model
# code shared). Zero padding adds only exact zero products, so no product and no
# nonzero summand changes; only how XLA groups the fp32 sums may differ per target,
# and the CPU route's accuracy is judged by its own reference check.
_BFLOAT16_GEMM_TILE_EXTENT = 16
type _MatrixRoute = Literal["canonical", "transposed_left", "transposed_right"]


@dataclass(frozen=True, slots=True)
class MatrixMultiplicationResult(DirectExecutionResult):
    """One fresh matrix product plus direct-route observations."""

    result: TensorView
    left_view_class: TensorViewClass
    right_view_class: TensorViewClass


def _matrix_product(left: jax.Array, right: jax.Array) -> tuple[jax.Array, jax.Array]:
    result = jnp.matmul(
        left, right, precision=jax.lax.Precision.HIGHEST, preferred_element_type=jnp.float32
    )
    finite = _all_finite(result)
    return result, finite


_execute_matrix_product = compile_program(_matrix_product)


def _matrix_product_with_transposed_left(
    physical_left: jax.Array,
    right: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    result = jax.lax.dot_general(
        physical_left,
        right,
        dimension_numbers=(((0,), (0,)), ((), ())),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    finite = _all_finite(result)
    return result, finite


_execute_matrix_product_with_transposed_left = compile_program(_matrix_product_with_transposed_left)


def _matrix_product_with_transposed_right(
    left: jax.Array,
    physical_right: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    result = jax.lax.dot_general(
        left,
        physical_right,
        dimension_numbers=(((1,), (1,)), ((), ())),
        precision=jax.lax.Precision.HIGHEST,
        preferred_element_type=jnp.float32,
    )
    finite = _all_finite(result)
    return result, finite


_execute_matrix_product_with_transposed_right = compile_program(
    _matrix_product_with_transposed_right
)


def _require_bfloat16_matrix_operands(
    left: jax.Array,
    right: jax.Array,
    left_contracting_dimension: int,
    right_contracting_dimension: int,
) -> tuple[int, int]:
    if left.ndim != _MATRIX_RANK or right.ndim != _MATRIX_RANK:
        raise ValueError("bfloat16 graph matrix operands must have rank two")
    if left.dtype != jnp.bfloat16 or right.dtype != jnp.bfloat16:
        raise ValueError("bfloat16 graph matrix operands must remain bfloat16")
    if left.shape[left_contracting_dimension] != right.shape[right_contracting_dimension]:
        raise ValueError("bfloat16 graph matrix operands differ in their shared dimension")
    left_noncontracting_dimension = 1 - left_contracting_dimension
    right_noncontracting_dimension = 1 - right_contracting_dimension
    return (
        left.shape[left_noncontracting_dimension],
        right.shape[right_noncontracting_dimension],
    )


def _padded_bfloat16_matrix_product(
    left: jax.Array,
    right: jax.Array,
    left_contracting_dimension: int,
    right_contracting_dimension: int,
) -> tuple[jax.Array, jax.Array]:
    """Retain fp32 accumulation for one bfloat16 dot with an fp32 result."""

    output_rows, output_columns = _require_bfloat16_matrix_operands(
        left,
        right,
        left_contracting_dimension,
        right_contracting_dimension,
    )

    def padded_extent(extent: int) -> int:
        return (
            (extent + _BFLOAT16_GEMM_TILE_EXTENT - 1) // _BFLOAT16_GEMM_TILE_EXTENT
        ) * _BFLOAT16_GEMM_TILE_EXTENT

    def padded_operand(source: jax.Array) -> jax.Array:
        return jnp.pad(
            source,
            tuple((0, padded_extent(extent) - extent) for extent in source.shape),
            mode="constant",
        )

    padded_result = jax.lax.dot_general(
        padded_operand(left),
        padded_operand(right),
        dimension_numbers=(
            ((left_contracting_dimension,), (right_contracting_dimension,)),
            ((), ()),
        ),
        precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32,
        preferred_element_type=jnp.float32,
    )
    result = padded_result[:output_rows, :output_columns]
    return result, _all_finite(result)


def matrix_multiplication(left: TensorView, right: TensorView) -> MatrixMultiplicationResult:
    """Multiply authenticated fp32 route-device matrices and publish one fresh product."""

    route = _require_input_contract(left, right)
    left_array = jax_backend.logical_array(left)
    right_array = jax_backend.logical_array(right)
    try:
        if route == "transposed_left":
            result_array, finite_flag = _execute_matrix_product_with_transposed_left(
                left_array,
                right_array,
            )
        elif route == "transposed_right":
            result_array, finite_flag = _execute_matrix_product_with_transposed_right(
                left_array,
                right_array,
            )
        else:
            result_array, finite_flag = _execute_matrix_product(left_array, right_array)
        result_array.block_until_ready()
        if not bool(jax.device_get(finite_flag)):
            raise KernelError(
                KernelErrorCode.NONFINITE,
                "matrix_multiplication produced a nonfinite result",
            )
        result = jax_backend.admit_array(
            result_array,
            NormalizedLayoutTransform.identity(_MATRIX_RANK),
        )
        require_fresh_kernel_output(
            (left, right),
            result,
            message="matrix product must have fresh storage",
        )
    except KernelError:
        raise
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"JAX matrix_multiplication execution failed: {error}",
        ) from error
    return MatrixMultiplicationResult(
        result=result,
        left_view_class=left.view_class,
        right_view_class=right.view_class,
    )


def _require_input_contract(left: TensorView, right: TensorView) -> _MatrixRoute:
    if type(left) is not TensorView or type(right) is not TensorView:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "matrix operands must be exact authenticated TensorViews",
        )
    jax_backend.reauthenticate_view(left)
    jax_backend.reauthenticate_view(right)
    if left.descriptor.rank != _MATRIX_RANK or right.descriptor.rank != _MATRIX_RANK:
        raise KernelError(KernelErrorCode.RANK_MISMATCH, "matrix operands must have rank two")
    if left.descriptor.shape_dimensions[1] != right.descriptor.shape_dimensions[0]:
        raise KernelError(
            KernelErrorCode.SHARED_DIMENSION_MISMATCH,
            "left columns must equal right rows",
        )
    transposed_left = jax_backend.is_rank_two_transpose(left)
    transposed_right = jax_backend.is_rank_two_transpose(right)
    if (
        left.descriptor.element_dtype is not ElementDataType.FP32
        or right.descriptor.element_dtype is not ElementDataType.FP32
        or (
            left.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            and not transposed_left
        )
        or (
            right.view_class is not TensorViewClass.CONTIGUOUS_ZERO_OFFSET_ROW_MAJOR
            and not transposed_right
        )
        or (transposed_left and transposed_right)
    ):
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "the direct JAX matrix route accepts canonical fp32 operands or one exact "
            "zero-copy rank-two transpose",
        )
    if not jax_backend.same_device(left, right):
        raise KernelError(KernelErrorCode.DEVICE_MISMATCH, "matrix operands must share one device")
    require_route_device(left, "the direct JAX matrix route")
    if transposed_left:
        return "transposed_left"
    if transposed_right:
        return "transposed_right"
    return "canonical"
