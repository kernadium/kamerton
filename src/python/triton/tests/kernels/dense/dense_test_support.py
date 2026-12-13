"""Independent scalar references and the canonical TOL-001 judge for the dense tests."""

from __future__ import annotations

import numpy as np
from kamerton_canonical.kernels.numeric_trace import NumericTraceRecorder
from kamerton_canonical.kernels.operators import LinearTraceRoute, NumericContext
from kamerton_canonical.kernels.operators import dense_backward as canonical_dense_backward

from tests.kernels.canonical_reduction_test_support import (
    CanonicalReduction,
    recorded_tolerances,
)


def reference_forward(
    input_values: list[list[float]],
    weight_values: list[list[float]],
    bias_values: list[float],
) -> list[list[float]]:
    """Evaluate the dense equation independently with explicit logical indices."""

    return [
        [
            sum(
                input_row[input_column] * weight_row[input_column]
                for input_column in range(len(input_row))
            )
            + bias_values[output_column]
            for output_column, weight_row in enumerate(weight_values)
        ]
        for input_row in input_values
    ]


def reference_backward(
    input_values: list[list[float]],
    weight_values: list[list[float]],
    gradient_values: list[list[float]],
) -> tuple[list[list[float]], list[list[float]], list[float]]:
    """Evaluate all three dense derivatives independently with explicit indices."""

    input_width = len(input_values[0])
    output_width = len(weight_values)
    batch_size = len(input_values)
    input_gradient = [
        [
            sum(
                gradient_values[batch_index][output_column]
                * weight_values[output_column][input_column]
                for output_column in range(output_width)
            )
            for input_column in range(input_width)
        ]
        for batch_index in range(batch_size)
    ]
    weight_gradient = [
        [
            sum(
                gradient_values[batch_index][output_column]
                * input_values[batch_index][input_column]
                for batch_index in range(batch_size)
            )
            for input_column in range(input_width)
        ]
        for output_column in range(output_width)
    ]
    bias_gradient = [
        sum(gradient_values[batch_index][output_column] for batch_index in range(batch_size))
        for output_column in range(output_width)
    ]
    return input_gradient, weight_gradient, bias_gradient


def canonical_bfloat16_parameter_gradients(
    input_values: list[list[float]],
    weight_values: list[list[float]],
    gradient_values: list[list[float]],
) -> dict[str, CanonicalReduction]:
    """The canonical FP32 weight and bias gradients of one BF16 dense backward, each judged with
    the reduction it records."""

    recorder = NumericTraceRecorder()
    result = canonical_dense_backward(
        np.asarray(input_values, dtype=np.float32),
        np.asarray(weight_values, dtype=np.float32),
        np.asarray(gradient_values, dtype=np.float32),
        NumericContext("bf16", recorder),
        LinearTraceRoute("dense"),
    )
    tolerances = recorded_tolerances(recorder)
    return {
        "weight_gradient": CanonicalReduction(
            np.asarray(result.weight_gradient, dtype=np.float32),
            tolerances["dense.weight_gradient"],
        ),
        "bias_gradient": CanonicalReduction(
            np.asarray(result.bias_gradient, dtype=np.float32),
            tolerances["dense.bias_gradient"],
        ),
    }
