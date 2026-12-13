"""Synthetic arithmetic controls; these numbers are not engine timing evidence."""

from __future__ import annotations

from decimal import Decimal

import pytest
from kamerton_benchmark.comparison.comparison_inputs import MAX_BLOCK_BUDGET
from kamerton_benchmark.comparison.comparison_statistics import RUNS_PER_BLOCK, compare_run_reports
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject


def synthetic_report(center: str, *, spread: str = "0", qualified: bool = True) -> JsonObject:
    return {
        "qualification": "qualified" if qualified else "unqualified",
        "precision": {
            "median": center,
            "range_over_median": spread,
            "all_estimates_positive": Decimal(center) > 0,
        },
    }


def test_should_reject_partial_block_when_only_three_run_reports_are_supplied() -> None:
    # Given: the final baseline member of a synthetic ABBA block is absent.
    reports = [synthetic_report("100") for _ in range(3)]
    # When: the compare step sees an incomplete block.
    with pytest.raises(BenchmarkError, match="complete ABBA blocks") as caught:
        compare_run_reports(reports)
    # Then: no partial ratio is fabricated.
    assert caught.value.code == "BENCH_COMPARISON_PARTIAL"


@pytest.mark.parametrize(
    "change", [pytest.param("80", id="gain"), pytest.param("120", id="regression")]
)
def test_should_report_signed_gain_when_whole_block_exceeds_its_spread(change: str) -> None:
    # Given: a complete synthetic block with zero empirical spread in either arm.
    reports = [synthetic_report(value) for value in ("100", change, change, "100")]
    # When: both baseline and change values use the mean of their two run medians.
    result = compare_run_reports(reports)
    # Then: improvement and regression retain their direction, never a publication claim.
    assert result["status"] == "separated"
    assert Decimal(str(result["gain"])) == 1 - Decimal(change) / 100


def test_should_remain_inconclusive_when_baseline_runs_disagree_despite_zero_within_spread() -> (
    None
):
    # Given: the explicit review counterexample, baseline 1/100 and change 2/2.
    reports = [synthetic_report(value) for value in ("1", "2", "2", "100")]
    # When: the spread threshold includes each arm's between-run range/median.
    result = compare_run_reports(reports)
    # Then: the apparent large gain does not exceed the baseline disagreement.
    assert result["status"] == "inconclusive"
    assert Decimal(str(result["spread_threshold"])) == Decimal(99) / Decimal("50.5")


def test_should_include_every_block_when_repeated_ratios_are_aggregated() -> None:
    # Given: synthetic block ratios 1/2, 1 and 2, including the slowest block.
    reports = [
        synthetic_report(value)
        for value in (
            "100",
            "50",
            "50",
            "100",
            "100",
            "100",
            "100",
            "100",
            "100",
            "200",
            "200",
            "100",
        )
    ]
    # When: aggregation uses the geometric mean of all three change/baseline ratios.
    result = compare_run_reports(reports)
    # Then: the gain is one minus that mean, not the best block or the mean itself.
    assert result["block_ratios"] == ["0.5", "1", "2"]
    assert Decimal(str(result["change_over_baseline"])) == 1
    assert Decimal(str(result["gain"])) == 0
    assert result["block_count"] == MAX_BLOCK_BUDGET
    assert result["run_count"] == MAX_BLOCK_BUDGET * RUNS_PER_BLOCK


@pytest.mark.parametrize(
    "center", [pytest.param("0", id="zero"), pytest.param("-1", id="negative")]
)
def test_should_leave_block_unranked_when_a_run_estimate_is_nonpositive(center: str) -> None:
    # Given: one nonpositive signed differential estimate in a complete block.
    reports = [synthetic_report(value) for value in ("100", center, "80", "100")]
    # When: the comparison considers every run's positivity.
    result = compare_run_reports(reports)
    # Then: no ratio or gain is fabricated.
    assert result["status"] == "unranked"
    assert result["gain"] is None and result["change_over_baseline"] is None


def test_should_leave_block_unranked_when_one_run_fails_ordinary_qualification() -> None:
    # Given: apparently faster medians but one run failed ordinary power/resource qualification.
    reports = [
        synthetic_report("100"),
        synthetic_report("80", qualified=False),
        synthetic_report("80"),
        synthetic_report("100"),
    ]
    # When: the ABBA calculation retains the run rather than dropping it.
    result = compare_run_reports(reports)
    # Then: the whole block is unranked.
    assert result["status"] == "unranked" and result["block_ratios"] == []


def test_should_remain_inconclusive_when_gain_equals_largest_within_run_spread() -> None:
    # Given: a synthetic 20% gain and one run's own spread of exactly 20%.
    reports = [
        synthetic_report("100", spread="0.2"),
        synthetic_report("80"),
        synthetic_report("80"),
        synthetic_report("100"),
    ]
    # When: separation requires strictly exceeding the maximum spread.
    result = compare_run_reports(reports)
    # Then: equality is not a gain claim.
    assert result["status"] == "inconclusive"
