"""Newton-Schulz iteration observation, quintic band, and SVD ellipse geometry for Muon."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

import numpy as np
from kamerton_benchmark.jsonio import JsonObject, JsonValue
from kamerton_canonical.data_type import Float64Tensor, FloatTensor
from kamerton_canonical.optimizer.muon import arithmetic as muon_arithmetic
from kamerton_canonical.optimizer.muon import newton_schulz as muon_newton_schulz

from .setup import binary32_number, binary64_number, nested_numbers, require_bitwise_equal

_QUINTIC_CUBE_EXPONENT: Final = 3
_QUINTIC_FIFTH_EXPONENT: Final = 5
_DERIVATIVE_LINEAR_FACTOR: Final = 3.0
_DISCRIMINANT_B_FACTOR: Final = 9.0
_DISCRIMINANT_AC_FACTOR: Final = 20.0
_CRITICAL_DENOMINATOR_FACTOR: Final = 10.0


@dataclass(frozen=True)
class NewtonSchulzTrace:
    """Recorded intermediates from five canonical FP32 Newton-Schulz iterations."""

    transposed: bool
    frobenius_norm: np.float32
    normalizer: np.float32
    iterates: list[FloatTensor]


def quintic_coefficients() -> tuple[float, float, float]:
    """Return the canonical binary32 Newton-Schulz quintic coefficients (a, b, c)."""
    return (
        float(muon_newton_schulz._COEFFICIENT_A),
        float(muon_newton_schulz._COEFFICIENT_B),
        float(muon_newton_schulz._COEFFICIENT_C),
    )


def quintic_value(singular_value: float) -> float:
    """Evaluate the canonical Newton-Schulz quintic polynomial p(s) = a s + b s^3 + c s^5."""
    coeff_a, coeff_b, coeff_c = quintic_coefficients()
    return (
        coeff_a * singular_value
        + coeff_b * (singular_value**_QUINTIC_CUBE_EXPONENT)
        + coeff_c * (singular_value**_QUINTIC_FIFTH_EXPONENT)
    )


def quintic_band() -> JsonObject:
    """Compute the invariant singular-value band between the quintic's positive critical points."""
    coeff_a, coeff_b, coeff_c = quintic_coefficients()
    discriminant = math.sqrt(
        _DISCRIMINANT_B_FACTOR * coeff_b * coeff_b - _DISCRIMINANT_AC_FACTOR * coeff_a * coeff_c
    )
    denominator = _CRITICAL_DENOMINATOR_FACTOR * coeff_c
    critical_low = math.sqrt((-_DERIVATIVE_LINEAR_FACTOR * coeff_b - discriminant) / denominator)
    critical_high = math.sqrt((-_DERIVATIVE_LINEAR_FACTOR * coeff_b + discriminant) / denominator)
    return {
        "low": quintic_value(critical_high),
        "high": quintic_value(critical_low),
        "derivation": (
            f"the quintic's values at its two positive critical points s = {critical_low!r} "
            f"(local max) and s = {critical_high!r} (local min); the interval between them maps "
            "into itself"
        ),
        "upstream_design_goal": "lim p^N(x) in [0.7, 1.3] for x in [0, 1] (Keller Jordan blog)",
    }


def observe_newton_schulz(direction: FloatTensor) -> NewtonSchulzTrace:
    """Replay the canonical FP32 Newton-Schulz owner and capture every iterate."""
    captured = muon_arithmetic.require_matrix(direction, "Muon direction")
    if not bool((captured != np.float32(0.0)).any()):
        zero = np.zeros(captured.shape, dtype=np.float32)
        return NewtonSchulzTrace(
            transposed=False,
            frobenius_norm=np.float32(0.0),
            normalizer=np.float32(muon_newton_schulz._NORM_FLOOR),
            iterates=[zero.copy() for _ in range(muon_newton_schulz._ITERATION_COUNT + 1)],
        )
    transposed = captured.shape[0] > captured.shape[1]
    working_input = captured.transpose().copy() if transposed else captured
    norm_squared = 0.0
    for element in working_input.flat:
        norm_squared = muon_arithmetic.add(
            norm_squared, muon_arithmetic.multiply(float(element), float(element))
        )
    frobenius_norm = muon_arithmetic.square_root(norm_squared)
    normalizer = max(frobenius_norm, muon_newton_schulz._NORM_FLOOR)
    working = muon_newton_schulz._normalize(working_input)
    iterates: list[FloatTensor] = [working.copy()]
    for _ in range(muon_newton_schulz._ITERATION_COUNT):
        gram = muon_newton_schulz._matrix_multiply(working, working.transpose())
        gram_squared = muon_newton_schulz._matrix_multiply(gram, gram)
        polynomial = muon_newton_schulz._linear_combination(
            gram,
            muon_newton_schulz._COEFFICIENT_B,
            gram_squared,
            muon_newton_schulz._COEFFICIENT_C,
        )
        projected = muon_newton_schulz._matrix_multiply(polynomial, working)
        working = muon_newton_schulz._linear_combination(
            working, muon_newton_schulz._COEFFICIENT_A, projected, None
        )
        iterates.append(working.copy())
    if transposed:
        iterates = [iterate.transpose().copy() for iterate in iterates]
    expected_final = muon_newton_schulz.orthogonalize_muon_direction(direction)
    require_bitwise_equal("Muon Newton-Schulz final iterate", iterates[-1], expected_final)
    return NewtonSchulzTrace(
        transposed=transposed,
        frobenius_norm=np.float32(frobenius_norm),
        normalizer=np.float32(normalizer),
        iterates=iterates,
    )


def singular_values_record(matrix: FloatTensor) -> list[JsonValue]:
    """Compute binary64 singular values of one FP32 iterate matrix."""
    values = np.linalg.svd(np.asarray(matrix, dtype=np.float64), compute_uv=False)
    return [binary64_number(float(item)) for item in values]


def newton_schulz_geometry(
    iterates: list[FloatTensor],
    left_vectors: Float64Tensor,
    right_transposed: Float64Tensor,
) -> JsonObject:
    """Compute binary64 ellipse display geometry tracked along fixed left singular vectors."""
    rotation = math.degrees(math.atan2(float(left_vectors[1, 0]), float(left_vectors[0, 0])))
    semi_axes: list[JsonValue] = []
    for iterate in iterates:
        stretched = np.asarray(iterate, dtype=np.float64).transpose() @ left_vectors
        axes: list[JsonValue] = [
            binary64_number(float(np.linalg.norm(stretched[:, column])))
            for column in range(left_vectors.shape[1])
        ]
        semi_axes.append(axes)
    first_transposed = np.asarray(iterates[0], dtype=np.float64).transpose()
    initial_axes = [
        float(np.linalg.norm(first_transposed @ left_vectors[:, column]))
        for column in range(left_vectors.shape[1])
    ]
    scalar_rows: list[list[float]] = [initial_axes]
    for _ in range(muon_newton_schulz._ITERATION_COUNT):
        scalar_rows.append([quintic_value(value) for value in scalar_rows[-1]])
    scalar_map: list[JsonValue] = [
        [binary64_number(value) for value in values] for values in scalar_rows
    ]
    polar_factor = np.asarray(left_vectors @ right_transposed, dtype=np.float64)
    return {
        "ellipse": {
            "rotation_degrees": binary64_number(rotation),
            "semi_axes": semi_axes,
            "note": "axes along the input's left singular vectors; tracked per direction",
        },
        "scalar_map": scalar_map,
        "polar_factor": nested_numbers(polar_factor, binary64_number),
        "polar_factor_note": (
            "exact orthogonalisation U V^T of the input (binary64 SVD), for comparison only"
        ),
    }


def build_newton_schulz_record(
    nesterov_input: FloatTensor,
    ns_trace: NewtonSchulzTrace,
    *,
    include_geometry: bool,
) -> JsonObject:
    """Serialize one matrix's Newton-Schulz trace with optional step-1..3 ellipse geometry."""
    left_raw, sigma_raw, right_raw = np.linalg.svd(nesterov_input.astype(np.float64))
    singular_history: list[JsonValue] = [
        singular_values_record(value) for value in ns_trace.iterates
    ]
    record: JsonObject = {
        "input": nested_numbers(nesterov_input, binary32_number),
        "input_singular_values": [binary64_number(float(value)) for value in sigma_raw],
        "frobenius_norm": binary32_number(ns_trace.frobenius_norm),
        "normalizer": binary32_number(ns_trace.normalizer),
        "iterates": [nested_numbers(value, binary32_number) for value in ns_trace.iterates],
        "singular_values": singular_history,
    }
    if include_geometry:
        record.update(
            newton_schulz_geometry(
                ns_trace.iterates,
                np.asarray(left_raw, dtype=np.float64),
                np.asarray(right_raw, dtype=np.float64),
            )
        )
    return record


def newton_schulz_definition() -> JsonObject:
    """Return canonical OPT-STATE-001 / NUMERICS-001 Newton-Schulz metadata."""
    coeff_a, coeff_b, coeff_c = quintic_coefficients()
    norm_floor = binary32_number(muon_newton_schulz._NORM_FLOOR)
    return {
        "coefficients": {
            "a": binary32_number(coeff_a),
            "b": binary32_number(coeff_b),
            "c": binary32_number(coeff_c),
        },
        "iterations": muon_newton_schulz._ITERATION_COUNT,
        "iteration": "A = X X^T;  B = b A + c A A;  X <- a X + B X",
        "normalization": (
            "X0 = U / max(||U||_F, 1e-7f)  (Frobenius norm with 1e-7f floor; "
            "exact zero input returns zero)"
        ),
        "epsilon": norm_floor,
        "norm_floor": norm_floor,
        "rectangular": (
            "transpose first when rows > columns, transpose back after "
            "(the tiny network's matrices are 2 x 2, so no transpose happens)"
        ),
        "precision": (
            "Ordered binary32 (FP32) throughout (NUMERICS-001). Every product and sum is "
            "rounded once to binary32, left to right, with no fused multiply-add and no BF16 "
            "working store."
        ),
        "result": (
            "approximate orthogonalisation: each singular value s goes through the quintic "
            "p(s) = a s + b s^3 + c s^5 five times; it lands inside the band below, not "
            "exactly at 1, so the result is close to but not equal to the polar factor U V^T"
        ),
        "band": quintic_band(),
    }
