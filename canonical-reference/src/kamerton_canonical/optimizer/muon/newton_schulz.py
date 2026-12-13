"""Five ordered FP32 Newton-Schulz steps; no vendor GEMM or BF16 working stores."""

import numpy as np

from ...data_type import FloatTensor
from ...data_type.binary32 import binary32_from_bits
from ..ports import OptimizerError
from . import arithmetic

# contract: NUMERICS-001 / Muon operation sequence.
_COEFFICIENT_A = binary32_from_bits(0x405C72B0)
_COEFFICIENT_B = binary32_from_bits(0xC098CCCD)
_COEFFICIENT_C = binary32_from_bits(0x40020419)
_NORM_FLOOR = binary32_from_bits(0x33D6BF95)
_ITERATION_COUNT = 5


def _matrix_multiply(left: FloatTensor, right: FloatTensor) -> FloatTensor:
    output_rows, shared_dimension = left.shape
    right_shared_dimension, output_columns = right.shape
    if shared_dimension != right_shared_dimension:
        raise OptimizerError("Muon working matrix dimensions disagree")
    result = np.empty((output_rows, output_columns), dtype=np.float32)
    for output_row in range(output_rows):
        for output_column in range(output_columns):
            accumulator = 0.0
            for shared_index in range(shared_dimension):
                product = arithmetic.multiply(
                    float(left[output_row, shared_index]),
                    float(right[shared_index, output_column]),
                )
                accumulator = arithmetic.add(accumulator, product)
            result[output_row, output_column] = accumulator
    return result


def _linear_combination(
    left: FloatTensor,
    left_coefficient: float,
    right: FloatTensor,
    right_coefficient: float | None,
) -> FloatTensor:
    result = np.empty_like(left)
    for output_row, output_column in np.ndindex(left.shape):
        left_product = arithmetic.multiply(left_coefficient, float(left[output_row, output_column]))
        right_value = float(right[output_row, output_column])
        right_product = (
            right_value
            if right_coefficient is None
            else arithmetic.multiply(right_coefficient, right_value)
        )
        result[output_row, output_column] = arithmetic.add(left_product, right_product)
    return result


def _normalize(direction: FloatTensor) -> FloatTensor:
    norm_squared = 0.0
    for element in direction.flat:
        square = arithmetic.multiply(float(element), float(element))
        norm_squared = arithmetic.add(norm_squared, square)
    divisor = max(arithmetic.square_root(norm_squared), _NORM_FLOOR)
    working = np.empty_like(direction)
    for output_row, output_column in np.ndindex(direction.shape):
        working[output_row, output_column] = arithmetic.divide(
            float(direction[output_row, output_column]), divisor
        )
    return working


def orthogonalize_muon_direction(direction: FloatTensor) -> FloatTensor:
    """Own all workspace and distinguish a zero input from underflow of its norm."""
    captured = arithmetic.require_matrix(direction, "Muon direction")
    # contract: test actual values, never norm_squared, before the zero shortcut.
    if not bool((captured != np.float32(0.0)).any()):
        return np.zeros(captured.shape, dtype=np.float32)
    transposed = captured.shape[0] > captured.shape[1]
    working = _normalize(captured.transpose().copy() if transposed else captured)
    for _iteration_number in range(_ITERATION_COUNT):
        gram = _matrix_multiply(working, working.transpose())
        gram_squared = _matrix_multiply(gram, gram)
        polynomial = _linear_combination(gram, _COEFFICIENT_B, gram_squared, _COEFFICIENT_C)
        projected = _matrix_multiply(polynomial, working)
        working = _linear_combination(working, _COEFFICIENT_A, projected, None)
    return working.transpose().copy() if transposed else working.copy()
