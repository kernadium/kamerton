"""Independent small exact controls for the specified Muon scalar and matrix law."""

import struct
from copy import replace

import numpy as np
import pytest

from kamerton_canonical.optimizer.muon import arithmetic, newton_schulz, update
from kamerton_canonical.optimizer.ports import OptimizerError
from tests.muon.support import muon_configuration


def test_should_preserve_signed_zero_when_each_primitive_materializes() -> None:
    # Given: IEEE negative zeros and exactly representable scalar operands.
    negative_zero = -0.0
    # When: Each primitive has its own canonical binary32 store.
    results = (
        arithmetic.add(negative_zero, negative_zero),
        arithmetic.multiply(0.0, -1.0),
        arithmetic.divide(negative_zero, 1.0),
    )
    # Then: Zero signs survive without fused or ambient-dependent rounding.
    assert [struct.pack("<f", value).hex() for value in results] == ["00000080"] * 3


def test_should_keep_underflowed_nonzero_direction_when_squared_norm_is_zero() -> None:
    # Given: A real nonzero fp32 input whose squared norm underflows to positive zero.
    direction = np.asarray([[0x00800000]], dtype=np.uint32).view(np.float32)
    floor = np.asarray(0x33D6BF95, dtype=np.uint32).view(np.float32)
    coefficient = np.asarray(0x405C72B0, dtype=np.uint32).view(np.float32)
    expected = np.float32(direction[0, 0] / floor)
    for _iteration_number in range(5):
        expected = np.float32(coefficient * expected)
    # When: Norm normalization and five NS steps operate on the actual nonzero input.
    observed = newton_schulz.orthogonalize_muon_direction(direction)
    # Then: The independent zero-Gram recurrence survives, unlike a false zero shortcut.
    assert observed.view(np.uint32)[0, 0] == expected.view(np.uint32)
    assert observed[0, 0] > 0.0


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((2, 3), id="wide"),
        pytest.param((3, 2), id="tall"),
    ],
)
def test_should_return_owned_positive_zeros_when_direction_is_entirely_zero(
    shape: tuple[int, int],
) -> None:
    # Given: An all-negative-zero source matrix in either orientation.
    direction = np.full(shape, -0.0, dtype=np.float32)
    original = direction.tobytes()
    # When: The true-zero shortcut publishes an independent workspace result.
    observed = newton_schulz.orthogonalize_muon_direction(direction)
    # Then: Every output bit is positive zero and the input never changes or aliases.
    assert not observed.view(np.uint32).any()
    assert not np.shares_memory(direction, observed)
    assert direction.tobytes() == original


def test_should_transpose_only_bits_when_original_matrix_is_tall() -> None:
    # Given: One small rectangular direction and its exact transpose.
    direction = np.asarray([[0.25, 0.5, -0.75], [-0.5, 0.25, 0.125]], dtype=np.float32)
    original = direction.tobytes()
    # When: The same oriented FP32 mechanism processes the wide and tall forms.
    wide = newton_schulz.orthogonalize_muon_direction(direction)
    tall = newton_schulz.orthogonalize_muon_direction(direction.transpose())
    # Then: Undoing orientation changes no value bits and neither result aliases the source.
    assert wide.transpose().tobytes() == tall.tobytes()
    assert direction.tobytes() == original
    assert not np.shares_memory(wide, direction)
    assert not np.shares_memory(tall, direction)


@pytest.mark.parametrize(
    "partial_freeze",
    [pytest.param(False, id="all-active"), pytest.param(True, id="full-shape-partial-freeze")],
)
def test_should_scale_only_matrix_delta_when_shared_rate_also_supplies_decay(
    monkeypatch: pytest.MonkeyPatch, partial_freeze: bool
) -> None:
    # Given: Exact recurrence values and an identity NS substitute isolate the master update.
    parameter = np.full((1, 4), 10.0, dtype=np.float32)
    gradient = np.full_like(parameter, 2.0)
    previous = np.full_like(parameter, 4.0)
    original = tuple(value.tobytes() for value in (parameter, gradient, previous))
    monkeypatch.setattr(update, "orthogonalize_muon_direction", lambda value: value.copy())
    active = np.ones(parameter.shape, dtype=np.bool_)
    if partial_freeze:
        active[0, 2:] = False
    # When: momentum=.5 gives new momentum3 and Nesterov direction2.5; shape4 gives factor.4.
    observed, momentum = update.update_muon_matrix(
        parameter=parameter,
        gradient=gradient,
        previous_momentum=previous,
        configuration=replace(
            muon_configuration("muon_hybrid32"), learning_rate=0.5, weight_decay=0.25
        ),
        active=active,
    )
    # Then: Unadjusted decay is.125 and adjusted delta is.5, giving8.25, with no source mutation.
    assert observed.tolist() == ([[8.25, 8.25, 10.0, 10.0]] if partial_freeze else [[8.25] * 4])
    assert momentum.tolist() == ([[3.0, 3.0, 4.0, 4.0]] if partial_freeze else [[3.0] * 4])
    assert tuple(value.tobytes() for value in (parameter, gradient, previous)) == original
    assert not any(
        np.shares_memory(observed, value) or np.shares_memory(momentum, value)
        for value in (parameter, gradient, previous)
    )


def test_should_refuse_without_source_change_when_norm_accumulation_overflows() -> None:
    # Given: Finite fp32 inputs whose squared norm cannot fit fp32.
    direction = np.full((1, 2), np.finfo(np.float32).max, dtype=np.float32)
    original = direction.tobytes()
    # When: Norm products cross the required immediate finite-store boundary.
    with pytest.raises(OptimizerError, match="finite binary32"):
        newton_schulz.orthogonalize_muon_direction(direction)
    # Then: The failure has not written the caller's input.
    assert direction.tobytes() == original


def test_should_round_each_ordered_dot_term_when_cancellation_would_expose_a_wide_reduction() -> (
    None
):
    # Given: A dot product that is zero in ascending binary32 order, but one in binary64.
    left = np.asarray([[16777216.0, 1.0, -16777216.0]], dtype=np.float32)
    right = np.ones((3, 1), dtype=np.float32)
    # When: The actual Newton-Schulz matrix-product leaf materializes every product and sum.
    observed = newton_schulz._matrix_multiply(left, right)
    # Then: The required result is positive zero, unlike a wide or reordered reduction.
    assert observed.view(np.uint32).tolist() == [[0]]
    assert sum(float(value) for value in left.flat) == 1.0


def test_should_accumulate_norm_in_logical_order_when_small_squares_are_half_ulp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: A norm whose two small squared terms round away separately, but not together.
    direction = np.asarray([[4096.0, 1.0, 1.0]], dtype=np.float32)
    observed: list[float] = []
    original = arithmetic.square_root

    def capture(value: float) -> float:
        observed.append(value)
        return original(value)

    monkeypatch.setattr(arithmetic, "square_root", capture)
    # When: The actual normalization leaf reduces ascending row-major stored binary32 terms.
    normalized = newton_schulz._normalize(direction)
    # Then: The dot/norm law cannot be replaced by a wide or pairwise NumPy reduction.
    assert observed == [16777216.0]
    assert normalized[0, 0] == np.float32(1.0)
    wide_norm_squared = 16777218.0
    assert sum(float(value) ** 2 for value in direction.flat) == wide_norm_squared
