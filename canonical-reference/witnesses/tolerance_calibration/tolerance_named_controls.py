"""Existing six-role case2a fault recipes, instantiated on current stores without fitting."""

import math
from dataclasses import dataclass, replace

import numpy as np

from kamerton_canonical.diagnostics.tolerance_calibration_records import calibrated_record_values
from kamerton_canonical.runner.tolerance_evidence.tolerance_calibration_controls import (
    stored_control_tensor,
)
from kamerton_canonical.runner.tolerance_evidence.tolerance_projection import ProjectedNumericRole
from kamerton_canonical.tensorpack import TensorDType, TensorRecord

_GATE = "blocks.00000000.gate_projection.weight"
_MATRIX_RANK = 2
_MINIMUM_CONTAMINATION_ROWS = 2
_SELECTED = frozenset(
    {
        ("apply03", "graph", _GATE),
        ("apply04", "graph", _GATE),
        ("apply04", "graph", "blocks.00000000.up_projection.weight"),
        ("apply04", "graph", "blocks.00000001.normalization_scale"),
        ("apply04", "graph", "blocks.00000001.up_projection.weight"),
        ("apply04", "moments", _GATE + ".first_moment"),
    }
)


@dataclass(frozen=True, slots=True)
class NamedControlSpecimens:
    """Independent stored specimens and explicit uninstantiated recipe mechanisms."""

    specimens: tuple[tuple[str, TensorRecord], ...] = ()
    gaps: tuple[str, ...] = ()


def _wrong_buffer_word(
    canonical: TensorRecord, center: TensorRecord
) -> tuple[TensorRecord | None, str | None]:
    values = calibrated_record_values(canonical)[0]
    high = calibrated_record_values(center)[0]
    if not bool(np.isfinite(values).all() and np.isfinite(high).all()):
        return None, "retained_later/wrong-buffer-word:requires finite C and H inputs"
    reference_maximum = float(np.max(np.abs(values - high)))
    if not math.isfinite(reference_maximum) or reference_maximum <= 0:
        return None, "retained_later/wrong-buffer-word:requires finite positive maxabs(C-H)"
    minimum = max(abs(float(values.flat[0])), 16 * reference_maximum)
    exponent = next(
        (value for value in range(-149, 128) if math.ldexp(1.0, value) >= minimum), None
    )
    if exponent is None:
        return None, "retained_later/wrong-buffer-word:no finite FP32 power-of-two store"
    mutation = np.frombuffer(canonical.payload, dtype="<f4").reshape(canonical.shape).copy()
    magnitude = math.ldexp(1.0, exponent)
    mutation.flat[0] = -magnitude if values.flat[0] >= 0 else magnitude
    return replace(canonical, payload=mutation.tobytes()), None


def current_named_specimens(
    role: ProjectedNumericRole, initial_master: TensorRecord | None
) -> NamedControlSpecimens:
    """Plant fixed first-row, opposite-sign word and row-contamination faults on current stores."""
    if role.identity[1] != "2a" or role.identity[3:] not in _SELECTED:
        return NamedControlSpecimens()
    stores = dict(role.records)
    canonical, center = stores["C"], stores["H1"]
    if canonical.dtype is not TensorDType.FP32:
        raise ValueError("named case2a controls require their original FP32 storage")
    values = calibrated_record_values(canonical)[0]
    first_row = values.copy()
    width = math.prod(canonical.shape[1:]) if canonical.shape else 1
    flat = first_row.reshape(-1)
    flat[:width] = np.where(flat[:width] == 0.0, 1.0, flat[:width] * 1.05)
    result = [("retained_original/fixed_first_row", stored_control_tensor(canonical, first_row))]
    word, gap = _wrong_buffer_word(canonical, center)
    if word is not None:
        result.append(("retained_later/wrong-buffer-word", word))
    if role.identity[3:] == ("apply04", "graph", _GATE):
        if len(canonical.shape) != _MATRIX_RANK or canonical.shape[0] < _MINIMUM_CONTAMINATION_ROWS:
            raise ValueError("named row contamination requires at least two matrix rows")
        row_bytes = canonical.shape[1] * 4
        result.append(
            (
                "retained_later/neighbour-row0-to-row1",
                replace(
                    canonical,
                    payload=canonical.payload[:row_bytes]
                    + canonical.payload[:row_bytes]
                    + canonical.payload[2 * row_bytes :],
                ),
            )
        )
        if initial_master is None or (
            initial_master.name,
            initial_master.dtype,
            initial_master.shape,
        ) != (canonical.name, canonical.dtype, canonical.shape):
            raise ValueError("named initial-master contamination requires its own current master")
        result.append(
            (
                "initial_master_row0_to_gradient_row1",
                replace(
                    canonical,
                    payload=canonical.payload[:row_bytes]
                    + initial_master.payload[:row_bytes]
                    + canonical.payload[2 * row_bytes :],
                ),
            )
        )
    return NamedControlSpecimens(tuple(result), () if gap is None else (gap,))
