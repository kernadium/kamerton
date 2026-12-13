"""Independent scalar FP32 recurrence and nonaliasing NS conditioning controls."""

import numpy as np
import pytest

from kamerton_canonical.optimizer.muon.newton_schulz import orthogonalize_muon_direction

_COEFFICIENTS = (0x405C72B0, 0xC098CCCD, 0x40020419)
_NORM_FLOOR_WORD = 0x33D6BF95
_ITERATIONS = 5


@pytest.mark.parametrize(
    "word",
    [
        pytest.param(0x3E800000, id="above-floor"),
        pytest.param(0x33800000, id="below-floor"),
        pytest.param(0x34000000, id="adjacent-power-above-floor"),
    ],
)
def test_should_match_independent_scalar_recurrence_when_norm_crosses_floor(word: int) -> None:
    # Given: An independent NumPy scalar oracle, not the reference primitive or matrix helpers.
    value = np.asarray(word, dtype=np.uint32).view(np.float32)[()]
    coefficient_a, coefficient_b, coefficient_c = np.asarray(_COEFFICIENTS, dtype=np.uint32).view(
        np.float32
    )
    floor = np.asarray(_NORM_FLOOR_WORD, dtype=np.uint32).view(np.float32)[()]
    norm = np.sqrt(np.float32(value * value), dtype=np.float32)
    working = np.float32(value / max(norm, floor))
    fourth_iteration = working
    for iteration in range(_ITERATIONS):
        gram = np.float32(working * working)
        gram_squared = np.float32(gram * gram)
        polynomial = np.float32(
            np.float32(coefficient_b * gram) + np.float32(coefficient_c * gram_squared)
        )
        projected = np.float32(polynomial * working)
        working = np.float32(np.float32(coefficient_a * working) + projected)
        if iteration == _ITERATIONS - 2:
            fourth_iteration = working
    # When: The complete production normalization and NS5 run on the same logical matrix.
    observed = orthogonalize_muon_direction(np.asarray([[value]], dtype=np.float32))
    # Then: Exact FP32 words agree, including b/c contributions and all five iterations.
    assert observed.view(np.uint32)[0, 0] == working.view(np.uint32)
    assert working.view(np.uint32) != fourth_iteration.view(np.uint32)
    assert int(working.view(np.uint32)) & 0xFFFF  # A BF16 working-store substitution is detectable.


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 3), id="wide"),
        pytest.param((3, 2), id="tall"),
        pytest.param((2, 2), id="square"),
    ],
)
def test_should_keep_finite_owned_workspace_when_direction_is_rank_deficient(
    shape: tuple[int, int],
) -> None:
    # Given: A rank-one matrix with cancellation, not an invertible full-rank polar-factor input.
    direction = np.full(shape, 0.25, dtype=np.float32)
    direction[:, 0] = -0.5
    before = direction.tobytes()
    # When: The ordinary finite five-polynomial sequence runs without singular-value fallbacks.
    result = orthogonalize_muon_direction(direction)
    # Then: No source alias, mutation, nonfinite sanitization or inverse-based refusal occurred.
    assert result.shape == direction.shape
    assert bool(np.isfinite(result).all())
    assert direction.tobytes() == before
    assert not np.shares_memory(result, direction)
