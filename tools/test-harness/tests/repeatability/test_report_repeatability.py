"""A timed forward session keeps its observed time; repeatability only labels it.

Synthetic intervals and output references, never route, timing or publication evidence.
"""

from __future__ import annotations

import pytest
from forward_session.test_report import _observations
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.jsonio import JsonObject, require_array, require_object
from kamerton_benchmark.repeatability.assessment import apply_report_repeatability

from .test_benchmark_repeatability import _fingerprint


def _timed_session(fingerprinted: bool) -> tuple[JsonObject, JsonObject]:
    """A session whose eight intervals produced a speed, with or without output fingerprints."""
    raw = _observations()
    report = derive_session_report(raw, "TEST_ONLY", ())
    if fingerprinted:
        intervals = require_array(
            require_object(raw["forward_session"], "metadata")["intervals"], ""
        )
        for ordinal, interval in enumerate(intervals):
            require_object(require_object(interval, "interval")["sample"], "sample")[
                "repeatability_fingerprint"
            ] = _fingerprint(ordinal)
    return raw, report


def _differ_in_last_interval(raw: JsonObject) -> None:
    intervals = require_array(require_object(raw["forward_session"], "metadata")["intervals"], "")
    sample = require_object(require_object(intervals[-1], "interval")["sample"], "sample")
    fingerprint = require_object(sample["repeatability_fingerprint"], "fingerprint")
    output = require_object(require_array(fingerprint["outputs"], "outputs")[0], "output")
    output["sha256"] = "8" * 64


@pytest.mark.parametrize(
    ("mismatched", "status", "reason"),
    [
        pytest.param(
            True, "mismatched", "repeatability_mismatch_fix_required", id="outputs-differ"
        ),
        pytest.param(False, "not_assessed", "repeatability_not_assessed", id="nothing-compared"),
    ],
)
def test_should_keep_the_observed_time_unqualified_when_repeats_are_not_shown_equal(
    mismatched: bool, status: str, reason: str
) -> None:
    # Given: a timed session with an observed speed, and repeats that differ or carry nothing
    # comparable (no fingerprints, as when the sessions never produced bound outputs).
    raw, report = _timed_session(fingerprinted=mismatched)
    observed = report["inference_speed"]
    assert require_object(observed, "speed")["status"] == "observed"
    if mismatched:
        _differ_in_last_interval(raw)
    # When: the repeatability assessment is applied to the report.
    labelled = apply_report_repeatability(report, raw)
    # Then: the time stays, labelled unqualified with the true repeatability status as reason.
    assert labelled["inference_speed"] == observed
    assert labelled["qualification"] == "unqualified"
    assert labelled["publication_eligible"] is False
    assert require_object(labelled["repeatability"], "repeatability")["status"] == status
    assert str(labelled["reason"]).split("; ")[-1] == reason


def test_should_name_no_mismatch_when_nothing_was_compared() -> None:
    # Given: a timed session whose samples bound no comparable outputs.
    raw, report = _timed_session(fingerprinted=False)
    # When: the repeatability assessment is applied.
    labelled = apply_report_repeatability(report, raw)
    # Then: neither the reason nor the speed label claims that compared outputs differed.
    assert "mismatch" not in str(labelled["reason"])
    assert "not_matched" not in str(labelled["inference_speed"])
    assert require_object(labelled["repeatability"], "repeatability")["reason"] == (
        "fewer_than_two_comparable_independent_executions"
    )


def test_should_leave_reason_and_time_unchanged_when_repeat_outputs_match() -> None:
    # Given: a timed session whose eight intervals bound identical outputs.
    raw, report = _timed_session(fingerprinted=True)
    before = (report["reason"], report["inference_speed"], report["qualification"])
    # When: the repeatability assessment is applied.
    labelled = apply_report_repeatability(report, raw)
    # Then: the match adds no reason and changes neither the time nor the qualification.
    assert require_object(labelled["repeatability"], "repeatability")["status"] == "matched"
    assert (labelled["reason"], labelled["inference_speed"], labelled["qualification"]) == before
