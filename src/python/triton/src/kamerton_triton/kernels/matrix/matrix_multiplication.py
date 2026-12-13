"""Typed launch boundary for standalone Triton matrix multiplication."""

from __future__ import annotations

from dataclasses import dataclass

from kamerton_triton._internal import torch_backend
from kamerton_triton._internal.tile_choices import TileChoiceEvidence
from kamerton_triton.data_type import (
    TensorView,
    TensorViewClass,
    TensorViewError,
)

from .._launch_support import DirectExecutionResult
from .._nonfinite import (
    NonfinitePhase,
    initialize_nonfinite_flag,
    record_matrix_launch,
    require_finite_or_defer,
)
from ..dense._strided_product import StridedOperand, StridedProduct, launch_strided_product
from ..errors import KernelError, KernelErrorCode
from . import _matrix_multiplication_support as support


@dataclass(frozen=True, slots=True)
class MatrixMultiplicationResult(DirectExecutionResult):
    """One fresh matrix product and exact direct-layout and tile observations."""

    result: TensorView
    left_view_class: TensorViewClass
    right_view_class: TensorViewClass
    tile_choice: TileChoiceEvidence


def matrix_multiplication(
    left: TensorView,
    right: TensorView,
    *,
    _finite_phase: NonfinitePhase | None = None,
) -> MatrixMultiplicationResult:
    """Evaluate [M,K] x [K,N] through the dense strided tl.dot product kernel."""

    support.require_direct_pair(left, right)
    support.require_compute_route(left, right)
    output_rows = left.descriptor.shape_dimensions[0]
    output_columns = right.descriptor.shape_dimensions[1]
    result_shape = (output_rows, output_columns)
    support.require_result_extent(result_shape)
    kernel_module = support.load_kernel_module()
    tensors = support.allocate_private_tensors(left, result_shape, _finite_phase)
    tile_choice = _launch(
        kernel_module,
        left,
        right,
        tensors,
        _finite_phase,
    )
    result = torch_backend.admit_contiguous_tensor(tensors.result)
    support.require_fresh(left, right, result)
    return MatrixMultiplicationResult(result, left.view_class, right.view_class, tile_choice)


def _launch(
    kernel_module: support.MatrixMultiplicationKernelModule,
    left: TensorView,
    right: TensorView,
    tensors: support.PrivateMatrixTensors,
    finite_phase: NonfinitePhase | None,
) -> TileChoiceEvidence:
    left_strides = left.descriptor.strides_elements
    right_strides = right.descriptor.strides_elements
    output_rows, shared_dimension = left.descriptor.shape_dimensions
    output_columns = right.descriptor.shape_dimensions[1]
    try:
        initialize_nonfinite_flag(kernel_module, tensors.nonfinite_flag, finite_phase)
        tile_choice = launch_strided_product(
            kernel_module,
            StridedProduct(
                StridedOperand(left, left_strides[0], left_strides[1]),
                StridedOperand(right, right_strides[1], right_strides[0]),
                None,
                tensors.result,
                left.descriptor.element_dtype,
                tensors.nonfinite_flag,
                (output_rows, output_columns, shared_dimension),
            ),
        )
        record_matrix_launch(finite_phase)
        require_finite_or_defer(
            tensors.nonfinite_flag,
            finite_phase,
            "matrix_multiplication",
        )
        return tile_choice
    except KernelError:
        raise
    except TensorViewError as error:
        raise KernelError(
            KernelErrorCode.UNSUPPORTED_VIEW_OR_DTYPE,
            "matrix_multiplication cannot expose one admitted storage view",
        ) from error
    except Exception as error:
        raise KernelError(
            KernelErrorCode.KERNEL_EXECUTION_FAILED,
            f"Triton matrix_multiplication launch failed: {error}",
        ) from error
