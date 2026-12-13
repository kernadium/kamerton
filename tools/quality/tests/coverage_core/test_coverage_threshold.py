"""Boundary tests for exact COV-001 integer threshold arithmetic."""

from __future__ import annotations

from kamerton_quality.coverage_core.coverage_gate import CoverageCounts, passes_threshold


def test_should_pass_when_aggregate_is_exactly_ninety_percent() -> None:
    # Given: coverage counts exactly at the ninety-percent threshold
    counts = CoverageCounts(900, 1000, 0, 0)
    # When: the integer threshold comparison is evaluated
    passed = passes_threshold(counts, 9000)
    # Then: exact threshold coverage passes
    assert passed


def test_should_fail_when_display_rounds_to_ninety_percent() -> None:
    # Given: coverage counts one unit below ninety percent despite display rounding
    counts = CoverageCounts(8999, 10000, 0, 0)
    # When: the integer threshold comparison is evaluated
    passed = passes_threshold(counts, 9000)
    # Then: the below-threshold coverage fails
    assert not passed
