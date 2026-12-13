"""Shared independent binary64 softmax-cross-entropy reference and binary32 ULP distance."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

_SIGN_BIT_MASK = 0x8000_0000
_LOGITS_RANK = 2


def binary32_ulp_distance(
    actual: float | np.float32,
    expected: float | np.float32,
) -> int:
    """Return the signed-magnitude IEEE-754 binary32 ULP distance between two finite values."""

    actual_f32 = np.float32(actual)
    expected_f32 = np.float32(expected)
    if not (np.isfinite(actual_f32) and np.isfinite(expected_f32)):
        raise ValueError("binary32_ulp_distance requires finite binary32 values")
    actual_bits = int(actual_f32.view(np.uint32))
    expected_bits = int(expected_f32.view(np.uint32))
    actual_ordered = actual_bits if actual_bits < _SIGN_BIT_MASK else _SIGN_BIT_MASK - actual_bits
    expected_ordered = (
        expected_bits if expected_bits < _SIGN_BIT_MASK else _SIGN_BIT_MASK - expected_bits
    )
    return abs(actual_ordered - expected_ordered)


def binary64_softmax_cross_entropy_reference(
    logits: npt.NDArray[np.float32],
    classes: npt.NDArray[np.uint32],
) -> tuple[np.float32, npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Compute compensated binary64 softmax cross-entropy loss, probabilities, and gradient.

    Uses ``log1p(sum_{j != argmax} exp(x_j - max))`` and a cancellation-free target gradient
    numerator ``-sum_{j != target} exp(x_j - max)`` in binary64 so subnormal tails like
    ``exp(-100)`` do not cancel against ``1.0``. Each returned value is rounded once to binary32.
    """

    if logits.ndim != _LOGITS_RANK or logits.shape[0] == 0 or logits.shape[1] == 0:
        raise ValueError("binary64_softmax_cross_entropy_reference requires non-empty 2D logits")
    if classes.ndim != 1 or classes.shape[0] != logits.shape[0]:
        raise ValueError(
            "binary64_softmax_cross_entropy_reference requires 1D classes matching logits rows"
        )
    if not bool(np.all(np.isfinite(logits))):
        raise ValueError("binary64_softmax_cross_entropy_reference requires finite logits")
    class_indices = classes.astype(np.int64)
    if bool(np.any((class_indices < 0) | (class_indices >= logits.shape[1]))):
        raise ValueError(
            "binary64_softmax_cross_entropy_reference requires class indices within logit columns"
        )

    logits_f64 = logits.astype(np.float64)
    row_indices = np.arange(logits_f64.shape[0])
    peak_columns = np.argmax(logits_f64, axis=1)
    peaks = logits_f64[row_indices, peak_columns][:, np.newaxis]
    shifted = logits_f64 - peaks
    exponentials = np.exp(shifted)
    columns = np.arange(logits_f64.shape[1])[np.newaxis, :]
    is_peak = columns == peak_columns[:, np.newaxis]
    non_peak_sum = np.sum(np.where(is_peak, 0.0, exponentials), axis=1)
    denominators = (1.0 + non_peak_sum)[:, np.newaxis]
    probabilities = exponentials / denominators
    selected_shifted = shifted[row_indices, class_indices]
    row_loss = np.log1p(non_peak_sum) - selected_shifted
    expected_loss = np.float32(np.mean(row_loss))
    is_target = columns == class_indices[:, np.newaxis]
    grad_numerator = np.where(
        is_target,
        -np.sum(np.where(is_target, 0.0, exponentials), axis=1)[:, np.newaxis],
        exponentials,
    )
    expected_gradient = (grad_numerator / denominators) / logits.shape[0]
    return expected_loss, probabilities.astype(np.float32), expected_gradient.astype(np.float32)
