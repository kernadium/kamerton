"""Paired-block analysis; no engine execution, early stopping or official ranking."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal, localcontext
from statistics import NormalDist

from ..comparison.comparison_statistics import RUNS_PER_BLOCK
from ..jsonio import BenchmarkError, JsonObject
from ..statistics import decimal_text

MINIMUM_SCORED_BLOCKS = 4
MINIMUM_PILOT_BLOCKS = 4
MINIMUM_INTERVAL_BLOCKS = 2
MINIMUM_DETECTABLE_GAIN = Decimal("0.03")
TARGET_POWER = Decimal("0.80")
DEFAULT_WALL_SECONDS = 1800
MAXIMUM_WALL_SECONDS = 10800

# NIST e-Handbook, Critical Values of Student's t Distribution, column0.975:
# https://www.itl.nist.gov/div898/handbook/eda/section3/eda3672.htm
# Retrieved2026-10-25, unversioned. Add0.001 to each published3-decimal value,
# then use the nearest LOWER tabulated df (cap30), conservatively widening CI.
_T_CRITICAL = (
    Decimal("12.707"),
    Decimal("4.304"),
    Decimal("3.183"),
    Decimal("2.777"),
    Decimal("2.572"),
    Decimal("2.448"),
    Decimal("2.366"),
    Decimal("2.307"),
    Decimal("2.263"),
    Decimal("2.229"),
    Decimal("2.202"),
    Decimal("2.180"),
    Decimal("2.161"),
    Decimal("2.146"),
    Decimal("2.132"),
    Decimal("2.121"),
    Decimal("2.111"),
    Decimal("2.102"),
    Decimal("2.094"),
    Decimal("2.087"),
    Decimal("2.081"),
    Decimal("2.075"),
    Decimal("2.070"),
    Decimal("2.065"),
    Decimal("2.061"),
    Decimal("2.057"),
    Decimal("2.053"),
    Decimal("2.049"),
    Decimal("2.046"),
    Decimal("2.043"),
)
_Z_POWER = Decimal(str(NormalDist().inv_cdf(float(TARGET_POWER))))


def abba_ratios(durations: list[int]) -> list[Decimal]:
    """One observation per complete fresh ABBA block; steps are not replicates."""
    if not durations or len(durations) % RUNS_PER_BLOCK:
        raise BenchmarkError("BENCH_TUNING_BLOCK", "complete fresh ABBA blocks are required")
    if any(type(value) is not int or value <= 0 for value in durations):
        raise BenchmarkError("BENCH_TUNING_DURATION", "positive integer durations are required")
    with localcontext() as context:
        context.prec = 40
        return [
            Decimal(durations[index + 1] + durations[index + 2])
            / Decimal(durations[index] + durations[index + 3])
            for index in range(0, len(durations), RUNS_PER_BLOCK)
        ]


def _log_summary(ratios: list[Decimal]) -> tuple[Decimal, Decimal]:
    if len(ratios) < MINIMUM_INTERVAL_BLOCKS or any(
        not value.is_finite() or value <= 0 for value in ratios
    ):
        raise BenchmarkError(
            "BENCH_TUNING_BLOCK", "at least two positive block ratios are required"
        )
    with localcontext() as context:
        context.prec = 40
        values = [value.ln() for value in ratios]
        mean = sum(values) / Decimal(len(values))
        variance = sum((value - mean) ** 2 for value in values) / Decimal(len(values) - 1)
        return mean, variance.sqrt()


def _critical(block_count: int) -> Decimal:
    return _T_CRITICAL[min(block_count - 1, len(_T_CRITICAL)) - 1]


def paired_interval(durations: list[int], *, complete: bool = True) -> JsonObject:
    """Conservative paired95% t interval for the geometric mean block ratio.

    Assumes independent, approximately normal block log ratios. Fresh processes
    do not prove independence; shared drift can invalidate this model. Preserve
    all blocks and the explicit assumptions, never call an inconclusive interval
    equivalence. A truncated fixed-count score cannot establish separation.
    """
    ratios = abba_ratios(durations)
    mean, deviation = _log_summary(ratios)
    with localcontext() as context:
        context.prec = 40
        half_width = _critical(len(ratios)) * deviation / Decimal(len(ratios)).sqrt()
        ratio = mean.exp()
        lower, upper = (mean - half_width).exp(), (mean + half_width).exp()
        direction = (
            ("faster" if upper < 1 else "slower" if lower > 1 else "inconclusive")
            if complete
            else "inconclusive"
        )
        return {
            "direction": direction,
            "change_over_baseline": decimal_text(ratio),
            "observed_gain": decimal_text(1 - ratio),
            "paired_95_interval": {"lower": decimal_text(lower), "upper": decimal_text(upper)},
            "within_three_percent_margin": upper <= 1 + MINIMUM_DETECTABLE_GAIN,
            "estimator": "geometric_mean_of_ABBA_duration_ratios",
            "interval_estimator": "conservative_Student_t_on_block_log_ratios",
            "uncertainty_unit": "fresh_ABBA_block",
            "block_count": len(ratios),
            "run_count": len(durations),
            "block_ratios": [decimal_text(value) for value in ratios],
            "log_ratio_sample_standard_deviation": decimal_text(deviation),
            "critical_value": decimal_text(_critical(len(ratios))),
            "critical_degrees_of_freedom_used": min(len(ratios) - 1, len(_T_CRITICAL)),
            "complete_frozen_score": complete,
            "assumptions": [
                "independent_blocks_not_proven_by_fresh_processes",
                "approximately_normal_block_log_ratios",
                "no_unresolved_systematic_method_bias",
                "no_data_dependent_scored_count_or_early_stopping",
            ],
            "publication_eligible": False,
        }


def pilot_required_blocks(durations: list[int]) -> int:
    """Plan from pilot SD, not its gain;80% is a target, not achieved power.

    NIST e-Handbook7.2.2.2, Sample sizes required, retrieved2026-10-25:
    https://www.itl.nist.gov/div898/handbook/prc/section2/prc222.htm
    Paired log ratios are one mean; delta=abs(log0.97). A bounded conservative
    t-critical refinement avoids treating a small pilot's SD as known sigma.
    """
    _mean, deviation = _log_summary(abba_ratios(durations))
    with localcontext() as context:
        context.prec = 40
        shift = -(1 - MINIMUM_DETECTABLE_GAIN).ln()
        count = MINIMUM_SCORED_BLOCKS
        for _iteration in range(32):
            estimate = ((_critical(count) + _Z_POWER) * deviation / shift) ** 2
            proposed = max(MINIMUM_SCORED_BLOCKS, int(estimate.to_integral_value(ROUND_CEILING)))
            if proposed <= count:
                return count
            count = proposed
    raise BenchmarkError("BENCH_TUNING_PILOT", "pilot sizing did not converge within its bound")


@dataclass(frozen=True, slots=True)
class ScoredBlockBudget:
    """Keep elapsed time, original cap and post-score reserve distinct and explicitly named."""

    elapsed_ns: int
    wall_seconds: int
    minimum_blocks: int = MINIMUM_SCORED_BLOCKS
    reserved_memory_ns: int = 0


def freeze_scored_blocks(
    durations: list[int], block_wall_ns: list[int], *, budget: ScoredBlockBudget
) -> JsonObject:
    """Freeze counts once before score, retaining insufficient-budget planning honestly."""
    elapsed_ns = budget.elapsed_ns
    wall_seconds = budget.wall_seconds
    minimum_blocks = budget.minimum_blocks
    reserved_memory_ns = budget.reserved_memory_ns
    if (
        type(wall_seconds) is not int
        or not 1 <= wall_seconds <= MAXIMUM_WALL_SECONDS
        or type(elapsed_ns) is not int
        or elapsed_ns < 0
        or type(reserved_memory_ns) is not int
        or reserved_memory_ns < 0
        or type(minimum_blocks) is not int
        or minimum_blocks < MINIMUM_SCORED_BLOCKS
        or len(block_wall_ns) != len(durations) // RUNS_PER_BLOCK
        or any(type(value) is not int or value <= 0 for value in block_wall_ns)
    ):
        raise BenchmarkError("BENCH_TUNING_PILOT", "pilot wall/count declaration is invalid")
    required = max(minimum_blocks, pilot_required_blocks(durations))
    # Memory is untimed, but both post-score collectors still consume the SAME fixed wall cap.
    remaining = max(0, wall_seconds * 1_000_000_000 - elapsed_ns - reserved_memory_ns)
    predicted_block = max(block_wall_ns)
    available = remaining // predicted_block
    selected = min(required, available)
    return {
        "scored_block_count": selected if selected >= MINIMUM_SCORED_BLOCKS else 0,
        "required_block_count_estimate": required,
        "available_block_count_estimate": available,
        "pilot_block_count": len(block_wall_ns),
        "minimum_detectable_gain": decimal_text(MINIMUM_DETECTABLE_GAIN),
        "target_power": decimal_text(TARGET_POWER),
        "power_is_planning_target_not_guarantee": True,
        "wall_budget_seconds": wall_seconds,
        "elapsed_at_freeze_ns": elapsed_ns,
        "predicted_block_wall_ns": predicted_block,
        "reserved_memory_wall_ns": reserved_memory_ns,
        "planning_target_fits_budget": selected >= required,
        "scored_counts_frozen_before_scoring": True,
        "pilot_included_in_scored_statistics": False,
    }


def descriptive_before_time(durations: list[int], work_count: int) -> JsonObject:
    """Keep the before time from all fresh baseline members, never subtract it."""
    if type(work_count) is not int or work_count < 1:
        raise BenchmarkError("BENCH_TUNING_WORK", "fixed work must be positive")
    abba_ratios(durations)
    baseline = [
        value
        for index, value in enumerate(durations)
        if index % RUNS_PER_BLOCK in (0, RUNS_PER_BLOCK - 1)
    ]
    return {
        "total_duration_ns": sum(baseline),
        "completed_work": len(baseline) * work_count,
        "duration_per_completed_work_ns": decimal_text(
            Decimal(sum(baseline)) / Decimal(len(baseline) * work_count)
        ),
        "scope": "startup_inclusive",
        "stored_time_is_a_comparison_arm": False,
        "baseline_subtracted": False,
    }
