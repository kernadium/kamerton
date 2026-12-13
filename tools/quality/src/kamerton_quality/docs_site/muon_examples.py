"""Observe existing Muon kernel helpers for a small, explicitly educational matrix."""

from __future__ import annotations

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.optimizer.muon import newton_schulz as owner


def muon_example() -> JsonObject:
    direction = np.array([[1.0, 0.25], [-0.5, 0.75]], dtype=np.float32)
    working = owner._normalize(direction.copy())
    frames: list[JsonValue] = []
    for ordinal in range(owner._ITERATION_COUNT + 1):
        frames.append(
            {
                "iteration": ordinal,
                "working": working.tolist(),
                "binary32_hex": working.astype("<f4").tobytes().hex(),
                "singular_values_geometry": np.linalg.svd(
                    working.astype(np.float64), compute_uv=False
                ).tolist(),
            }
        )
        if ordinal == owner._ITERATION_COUNT:
            break
        gram = owner._matrix_multiply(working, working.transpose())
        squared = owner._matrix_multiply(gram, gram)
        polynomial = owner._linear_combination(
            gram, owner._COEFFICIENT_B, squared, owner._COEFFICIENT_C
        )
        projected = owner._matrix_multiply(polynomial, working)
        working = owner._linear_combination(working, owner._COEFFICIENT_A, projected, None)
    if not np.array_equal(working, owner.orthogonalize_muon_direction(direction)):
        raise ValueError("Educational helper observations differ from the actual Muon owner")
    return {
        "scope": "current_kernel_helper_observations_not_engine_or_optimizer_ranking",
        "input": direction.tolist(),
        "frames": frames,
        "coefficients": [owner._COEFFICIENT_A, owner._COEFFICIENT_B, owner._COEFFICIENT_C],
        "geometry_scope": "Binary64 singular values describe the drawn ellipse only; "
        "they are not working stores, optimizer inputs or claimed exact polar factors.",
    }
