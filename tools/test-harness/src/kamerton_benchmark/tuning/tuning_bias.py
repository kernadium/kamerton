"""Predeclared A/A diagnostics over the actual campaign census, never bias proof."""

from __future__ import annotations

from decimal import Decimal, localcontext
from math import comb

from ..jsonio import MAXIMUM_JSON_ARRAY_ITEMS, BenchmarkError, JsonObject, JsonValue
from ..statistics import decimal_text

_ALPHA_DENOMINATOR = 20
_FASTER = "faster"
_SLOWER = "slower"


def separation_threshold(cell_count: int) -> int:
    """Smallest k whose exact Binomial(n,.05) upper tail is BELOW .05; n+1 if none."""
    if type(cell_count) is not int or not 1 <= cell_count <= MAXIMUM_JSON_ARRAY_ITEMS:
        raise BenchmarkError("BENCH_TUNING_BIAS", "invalid actual A/A cell count")
    denominator = _ALPHA_DENOMINATOR**cell_count
    tail = denominator
    mass = (_ALPHA_DENOMINATOR - 1) ** cell_count
    for failures in range(cell_count + 1):
        if tail * _ALPHA_DENOMINATOR < denominator:
            return failures
        tail -= mass
        if failures < cell_count:
            mass = mass * (cell_count - failures) // ((failures + 1) * (_ALPHA_DENOMINATOR - 1))
    return cell_count + 1


def before_bias_plan(cell_ids: list[str]) -> JsonObject:
    """Retain this fixed census/rule BEFORE scoring; do not infer n from retained successes."""
    if not cell_ids or len(set(cell_ids)) != len(cell_ids) or any(not value for value in cell_ids):
        raise BenchmarkError("BENCH_TUNING_BIAS", "A/A census must contain unique nonempty cells")
    return {
        "cell_ids": list[JsonValue](cell_ids),
        "actual_cell_count": len(cell_ids),
        "separation_flag_count": separation_threshold(len(cell_ids)),
        "separation_rule": "smallest_k_with_Binomial_n_0.05_upper_tail_strictly_below_0.05",
        "sign_rule": "exact_two_sided_Binomial_half_tail_strictly_below_0.05",
        "ties": "point_estimate_exactly_one_excluded_from_sign_denominator",
        "assumption": "independent_calibrated_cells_not_established_by_fresh_processes",
        "shared_drift_can_correlate_cells": True,
        "flag_requires_investigation_not_proof_of_bias": True,
        "unresolved_systematic_lean_invalidates_tuning_judgements": True,
    }


def assess_before_bias(plan: JsonObject, replayed_results: dict[str, JsonObject]) -> JsonObject:
    """Caller supplies already authenticated A/A reports; this performs no discovery or runs."""
    cells = plan["cell_ids"]
    if not isinstance(cells, list) or any(not isinstance(cell, str) for cell in cells):
        raise BenchmarkError("BENCH_TUNING_BIAS", "invalid predeclared census")
    names = [str(cell) for cell in cells]
    if before_bias_plan(names) != plan or set(replayed_results) != set(names):
        raise BenchmarkError("BENCH_TUNING_BIAS", "changed census or missing/extra A/A cell")
    directions: list[str] = []
    plus = minus = 0
    for name in names:
        result = replayed_results[name]
        if (
            result.get("complete_frozen_score") is not True
            or result.get("fitness_checks_passed") is not True
        ):
            raise BenchmarkError(
                "BENCH_TUNING_BIAS", "incomplete/unfit cell is not a negative bias check"
            )
        ratio = Decimal(str(result["change_over_baseline"]))
        direction = str(result["direction"])
        if (
            not ratio.is_finite()
            or ratio <= 0
            or direction not in {_FASTER, _SLOWER, "inconclusive"}
        ):
            raise BenchmarkError("BENCH_TUNING_BIAS", "invalid replayed A/A estimate")
        directions.append(direction)
        plus += ratio > 1
        minus += ratio < 1
    denominator = 1 << (plus + minus)
    numerator = min(
        denominator, 2 * sum(comb(plus + minus, index) for index in range(min(plus, minus) + 1))
    )
    separated = sum(direction in {_FASTER, _SLOWER} for direction in directions)
    with localcontext() as context:
        context.prec = 40
        p_value = decimal_text(Decimal(numerator) / Decimal(denominator))
    return {
        "plan": plan,
        "separated_cells": separated,
        "separation_flag": separated >= int(str(plan["separation_flag_count"])),
        "sign_denominator": plus + minus,
        "exact_ties_excluded": len(names) - plus - minus,
        "ratio_above_one": plus,
        "ratio_below_one": minus,
        "two_sided_sign_p": p_value,
        "sign_flag": numerator * _ALPHA_DENOMINATOR < denominator,
        "bias_proven": False,
        "independence_proven": False,
        "publication_eligible": False,
    }
