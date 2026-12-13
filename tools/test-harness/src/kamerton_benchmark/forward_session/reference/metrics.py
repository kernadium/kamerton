"""Element-wise and ULP difference metrics for stored forward-session outputs."""

from __future__ import annotations

import numpy as np
from kamerton_canonical.diagnostics.norm2 import maximum_finite_relative_error
from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

from ...jsonio import BenchmarkError, JsonObject


def median_reference_magnitude(reference_output: TensorRecord) -> float:
    """Median |reference| over the stored reference output; refuses non-finite tensors."""
    reference_values, _ = calibrated_record_values(reference_output)
    if not bool(np.isfinite(reference_values).all()):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "reference output is not finite")
    return float(np.median(np.abs(reference_values)))


def output_differences(reference: TensorRecord, engine: TensorRecord) -> JsonObject:
    """Element count, largest absolute and relative difference, and ULPs of the stored dtype."""
    reference_values, _ = calibrated_record_values(reference)
    engine_values, _ = calibrated_record_values(engine)
    if not bool(np.isfinite(reference_values).all()):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "reference output is not finite")
    if not bool(np.isfinite(engine_values).all()):
        raise BenchmarkError("BENCH_REFERENCE_CHECK", "engine output is not finite")
    error = np.abs(engine_values - reference_values)
    distance = word_distances(reference, engine)
    return {
        "storage_dtype": "bf16" if reference.dtype is TensorDType.BF16 else "fp32",
        "element_count": int(reference_values.size),
        "differing_element_count": int(np.count_nonzero(distance)),
        "maximum_absolute_difference": float(np.max(error)),
        "maximum_relative_difference": maximum_finite_relative_error(reference_values, error),
        "maximum_ulp_distance": int(np.max(distance)),
    }


def ulp_distance(first: TensorRecord, second: TensorRecord) -> int:
    """The largest distance, in steps of the stored type, between two stored outputs."""
    return int(np.max(word_distances(first, second)))


def word_distances(
    first: TensorRecord, second: TensorRecord
) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    return np.abs(_ordered_words(first) - _ordered_words(second))


def _ordered_words(record: TensorRecord) -> np.ndarray[tuple[int], np.dtype[np.int64]]:
    """Stored words on one integer line: adjacent representable values differ by one.

    Sign-magnitude words map to signed integers (negative words to minus their magnitude), so
    both zeros meet at 0 and the difference of two finite words counts the ULP steps between them.
    """
    bf16 = record.dtype is TensorDType.BF16
    words = np.frombuffer(record.payload, dtype="<u2" if bf16 else "<u4").astype(np.int64)
    # contract: TENSORPACK-001 stores BF16 as 16-bit and FP32 as 32-bit sign-magnitude words.
    sign = 1 << (15 if bf16 else 31)
    magnitude = words & (sign - 1)
    return np.where(words & sign, -magnitude, magnitude)


__all__ = [
    "median_reference_magnitude",
    "output_differences",
    "ulp_distance",
    "word_distances",
]
