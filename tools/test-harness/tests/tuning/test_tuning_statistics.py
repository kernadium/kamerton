"""Synthetic234 statistics/power controls, never engine timing or measured speedups."""

from dataclasses import replace
from decimal import Decimal

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.tuning.tuning_plan import pilot_freeze
from kamerton_benchmark.tuning.tuning_statistics import (
    ScoredBlockBudget,
    abba_ratios,
    descriptive_before_time,
    freeze_scored_blocks,
    paired_interval,
    pilot_required_blocks,
)

from tuning.test_tuning_comparison_integration import tuning_configuration


def _blocks(candidates: list[int]) -> list[int]:
    return [value for candidate in candidates for value in (10000, candidate, candidate, 10000)]


def test_should_reserve_both_memory_collectors_when_scored_counts_are_frozen() -> None:
    # Given: enough measured pilot budget for four score blocks only if memory is ignored.
    durations = _blocks([10000] * 4)
    budget = ScoredBlockBudget(elapsed_ns=20_000_000_000, wall_seconds=40)
    unreserved = freeze_scored_blocks(durations, [4_000_000_000] * 4, budget=budget)
    # When: both post-score collectors reserve eight seconds within the SAME original cap.
    reserved = freeze_scored_blocks(
        durations,
        [4_000_000_000] * 4,
        budget=replace(budget, reserved_memory_ns=8_000_000_000),
    )
    # Then: score count freezes insufficient, rather than consuming the memory budget silently.
    assert unreserved["scored_block_count"] == len(durations) // 4
    assert {
        key: reserved[key]
        for key in (
            "scored_block_count",
            "available_block_count_estimate",
            "reserved_memory_wall_ns",
        )
    } == {
        "scored_block_count": 0,
        "available_block_count_estimate": 3,
        "reserved_memory_wall_ns": 8_000_000_000,
    }


def test_should_label_memory_planning_bound_when_default_cap_has_no_cost_basis() -> None:
    # Given: sixteen completed synthetic pilot invocations, each with one second of wall cost.
    runs: list[JsonObject] = [
        {
            "started_ns": index * 1_000_000_000 + 1,
            "finished_ns": (index + 1) * 1_000_000_000 + 1,
            "report": {"tuning": {"duration_ns": 100}},
        }
        for index in range(16)
    ]
    declaration: JsonObject = {"tuning": tuning_configuration(), "wall_budget_evidence": None}
    # When: the default-cap planner freezes counts without any historical basis.
    freeze = pilot_freeze(runs, declaration, 1, 16_000_000_001, 0)
    # Then: both per-arm bounds are explicit NOT measurements, and absence alone is no refusal.
    plan = require_object(freeze["plan"], "plan")
    assert (
        plan["scored_block_count"]
        == require_object(declaration["tuning"], "tuning")["minimum_scored_blocks"]
    )
    assert plan["memory_reserve"] == {
        "basis": "planning_bound_twice_largest_pilot_invocation_wall",
        "per_arm_wall_ns": 2_000_000_000,
        "arm_count": 2,
        "total_wall_ns": 4_000_000_000,
    }


@pytest.mark.parametrize(
    "candidate,direction,margin",
    [(8000, "faster", True), (11000, "slower", False), (10000, "inconclusive", True)],
    ids=["case-0-8000-faster-true", "case-1-11000-slower-false", "case-2-10000-inconclusive-true"],
)
def test_should_separate_direction_from_the_three_percent_margin_when_checked(
    candidate: int, direction: str, margin: bool
) -> None:
    # Given: four complete synthetic blocks, not a physical independence claim.
    durations = _blocks([candidate] * 4)
    # When: the paired log-ratio interval is derived once from fixed scored counts.
    report = paired_interval(durations)
    # Then: direction, gain and the one-sided margin check are distinct.
    assert report["direction"] == direction
    assert report["within_three_percent_margin"] is margin
    assert Decimal(str(report["observed_gain"])) == 1 - Decimal(candidate) / 10000
    assert report["uncertainty_unit"] == "fresh_ABBA_block"
    assert (report["block_count"], report["run_count"]) == (4, 16)
    assert report["publication_eligible"] is False


def test_should_keep_a_small_measured_slowdown_visible_inside_the_margin_when_checked() -> None:
    # Given: a clear one-percent slowdown, smaller than the practical margin.
    report = paired_interval(_blocks([10100] * 4))
    # When: practical margin is not equivalence, zero gain or a keep decision.
    # Then: the assertion checks this exact declared outcome.
    assert report["direction"] == "slower" and report["within_three_percent_margin"] is True
    assert Decimal(str(report["observed_gain"])) == Decimal("-0.01")
    assert "decision" not in report and "equivalent" not in report.values()


def test_should_retain_every_block_when_noise_crosses_the_no_change_ratio() -> None:
    # Given: alternating synthetic faster/slower blocks and no best-run selection.
    durations = _blocks([8000, 12500, 8000, 12500])
    # When: all block ratios are the uncertainty observations.
    report = paired_interval(durations)
    # Then: the paired interval is wide and no equivalence claim is created.
    assert report["direction"] == "inconclusive"
    assert Decimal(str(report["change_over_baseline"])) == 1
    assert len(require_array(report["block_ratios"], "block ratios")) == len(durations) // 4
    assert "independent_blocks_not_proven_by_fresh_processes" in require_array(
        report["assumptions"], "assumptions"
    )


def test_should_keep_large_gain_inconclusive_when_score_is_truncated() -> None:
    # Given: an incomplete predeclared score whose complete blocks favor the candidate.
    report = paired_interval(_blocks([5000] * 4), complete=False)
    # When: observations/interval survive but do not earn separation after truncation.
    # Then: the assertion checks this exact declared outcome.
    assert report["direction"] == "inconclusive" and report["observed_gain"] == "0.5"
    assert report["complete_frozen_score"] is False


@pytest.mark.parametrize(
    "durations",
    [[], [1, 2, 3], [1, 2, 3, 0], [1, True, 3, 4]],
    ids=["case-0-", "case-1-1-2-3", "case-2-1-2-3-0", "case-3-1-true-3-4"],
)
def test_should_refuse_missing_nonpositive_or_noninteger_observations_when_checked(
    durations: list[int],
) -> None:
    # Given: no incomplete/malformed raw evidence can create a block ratio.
    # When: the declared input is submitted to the subject.
    # Then: the assertions below check the documented outcome.
    with pytest.raises(BenchmarkError):
        abba_ratios(durations)


def test_should_not_count_additional_correlated_steps_as_independent_blocks_when_checked() -> None:
    # Given: each invocation performs vastly more work, but the same four process blocks.
    durations = _blocks([8000, 9000, 8500, 8200])
    scaled = [value * 1000 for value in durations]
    # When: more work cannot narrow the interval by fabricating independent replicates.
    # Then: the assertion checks this exact declared outcome.
    assert paired_interval(durations) == paired_interval(scaled)


def test_should_size_pilot_from_variation_not_a_lucky_observed_gain_when_checked() -> None:
    # Given: the same log-ratio variation around two different candidate speeds.
    original = _blocks([9000, 11000, 10000, 12000])
    shifted = [value // 2 if index % 4 in (1, 2) else value for index, value in enumerate(original)]
    # When: a large lucky gain cannot shrink the scored count.
    # Then: the assertion checks this exact declared outcome.
    assert pilot_required_blocks(original) == pilot_required_blocks(shifted)


def test_should_freeze_sensitivity_targets_and_keep_insufficient_budget_explicit_when_checked() -> (
    None
):
    # Given: noisy pilot blocks and only room for four fresh scored blocks.
    pilot = _blocks([8000, 12000, 8500, 11500])
    # When: the unscored pilot freezes its bounded planning estimate.
    frozen = freeze_scored_blocks(
        pilot,
        [10_000_000_000] * 4,
        budget=ScoredBlockBudget(elapsed_ns=50_000_000_000, wall_seconds=90),
    )
    # Then: the3%/80% targets are not misrepresented as achieved sensitivity.
    assert frozen["scored_block_count"] == len(pilot) // 4
    assert frozen["planning_target_fits_budget"] is False
    assert frozen["minimum_detectable_gain"] == "0.03" and frozen["target_power"] == "0.8"
    assert frozen["pilot_included_in_scored_statistics"] is False


def test_should_refuse_to_score_when_the_pilot_exhausts_the_wall_budget() -> None:
    # Given: a completed pilot, but no budget for a meaningful fixed score.
    frozen = freeze_scored_blocks(
        _blocks([10000] * 4),
        [1_000_000_000] * 4,
        budget=ScoredBlockBudget(elapsed_ns=30_000_000_000, wall_seconds=30),
    )
    # When: it freezes zero scored blocks, not an adaptive fallback/retry.
    # Then: the assertion checks this exact declared outcome.
    assert frozen["scored_block_count"] == 0 and frozen["planning_target_fits_budget"] is False


@pytest.mark.parametrize("wall", [0, 10801, True], ids=["case-0-0", "case-1-10801", "case-2-true"])
def test_should_reject_a_budget_outside_the_approved_cap_when_checked(wall: int) -> None:
    # Given: the caller cannot turn a planning target into unbounded work.
    # When: the declared input is submitted to the subject.
    # Then: the assertions below check the documented outcome.
    with pytest.raises(BenchmarkError):
        freeze_scored_blocks(
            _blocks([10000] * 4),
            [1] * 4,
            budget=ScoredBlockBudget(elapsed_ns=0, wall_seconds=wall),
        )


def test_should_report_total_before_time_without_subtracting_a_stored_baseline_when_checked() -> (
    None
):
    # Given: actual baseline members of two synthetic ABBA blocks.
    report = descriptive_before_time([100, 80, 80, 120, 140, 100, 100, 160], 10)
    # When: all completed baseline work contributes, with no IPC/baseline subtraction.
    # Then: the assertion checks this exact declared outcome.
    assert (report["total_duration_ns"], report["completed_work"]) == (520, 40)
    assert report["duration_per_completed_work_ns"] == "13"
    assert (
        report["baseline_subtracted"] is False
        and report["stored_time_is_a_comparison_arm"] is False
    )
