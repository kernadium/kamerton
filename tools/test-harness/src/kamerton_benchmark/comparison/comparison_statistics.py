"""Arithmetic over every retained ABBA block, never a best-run selection."""

from __future__ import annotations

from decimal import Decimal
from statistics import median

from ..jsonio import BenchmarkError, JsonObject, require_object, require_string
from ..measurement.measurement_parameters import decimal_parameter
from ..statistics import decimal_text, geometric_mean
from .identity import is_comparison_report

ARM_ORDER = ("baseline", "change", "change", "baseline")
RUNS_PER_BLOCK = len(ARM_ORDER)


def compare_run_reports(reports: list[JsonObject]) -> JsonObject:
    """Reports must already have passed ordinary byte/custody replay."""
    if not reports or len(reports) % RUNS_PER_BLOCK:
        raise BenchmarkError("BENCH_COMPARISON_PARTIAL", "comparison needs complete ABBA blocks")
    centers: list[Decimal] = []
    spreads: list[Decimal] = []
    for report in reports:
        if is_comparison_report(report) or report["qualification"] != "qualified":
            return _result("unranked", len(reports), None, None, [])
        precision = require_object(report["precision"], "run precision")
        center = Decimal(require_string(precision["median"], "run median"))
        if not center.is_finite() or center <= 0 or precision["all_estimates_positive"] is not True:
            return _result("unranked", len(reports), None, None, [])
        centers.append(center)
        spreads.append(decimal_parameter(precision["range_over_median"], "run spread"))
    ratios = [
        (centers[index + 1] + centers[index + 2]) / (centers[index] + centers[index + 3])
        for index in range(0, len(centers), RUNS_PER_BLOCK)
    ]
    arm_spreads = []
    for arm in ("baseline", "change"):
        values = [
            value for index, value in enumerate(centers) if ARM_ORDER[index % RUNS_PER_BLOCK] == arm
        ]
        arm_spreads.append((max(values) - min(values)) / median(values))
    threshold = max(*spreads, *arm_spreads)
    ratio = geometric_mean(ratios)
    gain = Decimal(1) - ratio
    status = "separated" if abs(gain) > threshold else "inconclusive"
    return _result(status, len(reports), ratio, threshold, ratios)


def _result(
    status: str,
    run_count: int,
    ratio: Decimal | None,
    threshold: Decimal | None,
    ratios: list[Decimal],
) -> JsonObject:
    return {
        "status": status,
        "block_count": run_count // RUNS_PER_BLOCK,
        "run_count": run_count,
        "change_over_baseline": decimal_text(ratio) if ratio is not None else None,
        "gain": decimal_text(Decimal(1) - ratio) if ratio is not None else None,
        "spread_threshold": decimal_text(threshold) if threshold is not None else None,
        "block_ratios": [decimal_text(value) for value in ratios],
    }
