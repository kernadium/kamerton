"""A scored set a plan limit stopped keeps the labelled median of the intervals it timed."""

from pathlib import Path

import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.forward_session.time_budget_collection import point_outcome
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)

from . import session_repo_support
from .time_budget.test_time_budget_report import SPREAD_INTERVAL_NS, _raw, _session_raw

measured_bundle = session_repo_support.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]

# Five timed intervals across two starts (3 + 2): one 13.9% slower than four equal ones.
_MEASURED = 5
_PLANNED_INTERVALS = 9
_PER_START = 3


def _trim_scored_intervals(metadata: JsonObject, measured: int, limit_reason: str) -> None:
    starts = require_array(metadata["intervals"], "intervals")
    trimmed: list[JsonValue] = []
    remaining = measured
    for item in starts:
        if remaining <= 0:
            break
        start = require_object(item, "start")
        session = require_object(
            require_object(start["sample"], "sample")["session_time_budget"], "session"
        )
        durations = require_array(session["measured_intervals_ns"], "measured_intervals_ns")
        take = min(len(durations), remaining)
        session["measured_intervals_ns"] = durations[:take]
        session["measured_interval_count"] = take
        session["measured_duration_ns"] = durations[0]
        trimmed.append(start)
        remaining -= take
    metadata["intervals"] = trimmed
    metadata["limit_reason"] = limit_reason
    metadata["outcome"] = point_outcome(metadata, _PLANNED_INTERVALS)


def stopped_raw(measured: int, limit_reason: str = "retained_evidence") -> JsonObject:
    """A time-budget point whose scored set a plan limit stopped after `measured` intervals."""
    raw = _raw(first_interval_ns=SPREAD_INTERVAL_NS)
    metadata = require_object(raw["forward_session"], "metadata")
    _trim_scored_intervals(metadata, measured, limit_reason)
    return raw


@pytest.mark.parametrize(
    "limit_reason",
    [
        pytest.param("retained_evidence", id="retained-evidence"),
        pytest.param("scored_run_budget_seconds", id="scored-run-budget"),
    ],
)
def test_should_show_the_measured_median_unqualified_when_a_plan_limit_stopped_the_scored_set(
    limit_reason: str,
) -> None:
    # Given: a scored set stopped by a plan limit after five positive, fit, timed intervals.
    raw = stopped_raw(_MEASURED, limit_reason)
    assert require_object(raw["forward_session"], "metadata")["outcome"] == (
        "scored_outside_plan_limits"
    )
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: the median and range of the five are shown with partial-estimate labels, no steadiness.
    labels = [
        "scored_outside_plan_limits",
        f"limit_{limit_reason}",
        "measured_intervals_5_of_9",
    ]
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1139000",
    }
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    assert str(report["reason"]).split("; ") == [
        "inference_numerics_not_verified",
        *labels,
    ]
    assert report["precision"] is None


def test_should_keep_speed_on_battery_and_hide_on_lock_change_when_stopped_set_fails_fitness() -> (
    None
):
    # Given: a stopped scored set failing a closed host check (battery) vs an integrity check.
    battery_raw = stopped_raw(_MEASURED)
    battery_intervals = require_array(
        require_object(battery_raw["forward_session"], "metadata")["intervals"], "i"
    )
    battery_record = require_object(battery_intervals[-1], "interval")
    require_object(require_object(battery_record["after"], "boundary")["host"], "host")["mains"] = {
        "status": "offline"
    }
    lock_raw = stopped_raw(_MEASURED)
    lock_intervals = require_array(
        require_object(lock_raw["forward_session"], "metadata")["intervals"], "i"
    )
    lock_record = require_object(lock_intervals[-1], "interval")
    require_object(require_object(lock_record["after"], "boundary")["lock"], "lock")["inode"] = 2
    # When: both reports are derived.
    battery_report = derive_session_report(battery_raw, "TEST_ONLY", ())
    lock_report = derive_session_report(lock_raw, "TEST_ONLY", ())
    # Then: battery keeps the observed partial speed with labels, while lock change hides speed.
    assert battery_report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1139000",
    }
    assert "fitness_battery" in str(battery_report["reason"])
    assert "measured_intervals_5_of_9" in str(battery_report["reason"])
    assert lock_report["inference_speed"] == {
        "status": "not_measured",
        "reason": "precision_or_fitness_or_complete_set_not_satisfied",
    }
    assert "fitness_lock_identity_changed" in str(lock_report["reason"])
    assert "measured_intervals" not in str(lock_report["reason"])


def test_should_show_no_speed_when_a_plan_limit_stopped_the_set_before_any_timed_session() -> None:
    # Given: a scored set stopped by the evidence limit before its first measured RUN.
    raw = stopped_raw(0)
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: with no estimate there is no number and the reason names the outcome.
    assert report["inference_speed"] == {
        "status": "not_measured",
        "reason": "precision_or_fitness_or_complete_set_not_satisfied",
    }
    assert report["interval_estimates_ns_per_forward"] == []
    assert report["reason"] == "inference_numerics_not_verified; unmeasurable_within_plan_limits"


def test_should_keep_the_complete_set_report_when_no_plan_limit_stopped_it() -> None:
    # Given: nine timed intervals across three starts with no limit.
    raw = _raw()
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: the speed block and reason keep the complete-set shape, with its precision record.
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1000000",
    }
    assert report["reason"] == "inference_numerics_not_verified"
    assert require_object(report["precision"], "precision")["satisfies_precision_rule"] is True


def _stopped_set_envelope(measured_bundle: Path) -> JsonObject:
    """A published stopped-set campaign carrying the speed and reason the real producer derives.

    This synthetic campaign's fitness and memory observers are unavailable, so the speed and
    reason are derived from the fit synthetic stopped set and placed in the stopped-set report.
    """
    raw = _session_raw(measured_bundle, "")
    metadata = require_object(raw["forward_session"], "session")
    _trim_scored_intervals(metadata, _MEASURED, "retained_evidence")
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    shown = derive_session_report(stopped_raw(_MEASURED), "TEST_ONLY", ())
    report.update(inference_speed=shown["inference_speed"], reason=shown["reason"])
    return {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }


@pytest.mark.parametrize(
    "edit,hidden",
    [
        pytest.param(("", ""), False, id="intact"),
        pytest.param(("; measured_intervals_5_of_9", ""), False, id="no-count"),
        pytest.param(
            ("limit_retained_evidence", "limit_maximum_work_count"), False, id="other-limit"
        ),
        pytest.param(("; measured_intervals_5_of_9", ""), True, id="hidden-speed"),
    ],
)
def test_should_require_the_stopped_set_labels_when_its_median_is_published(
    measured_bundle: Path, edit: tuple[str, str], hidden: bool
) -> None:
    # Given: the published report of a scored set the evidence limit stopped after five intervals.
    envelope = _stopped_set_envelope(measured_bundle)
    cell = require_object(
        require_array(require_object(envelope["data"], "data")["cell_reports"], "cells")[0], "cell"
    )
    assert cell["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1139000",
    }
    # When: one label is removed or altered, with the median shown or hidden.
    removed, replacement = edit
    if removed:
        cell["reason"] = str(cell["reason"]).replace(removed, replacement)
    if hidden:
        cell["inference_speed"] = {
            "status": "not_measured",
            "reason": "precision_or_fitness_or_complete_set_not_satisfied",
        }
    # Then: a shown median is admitted only with every label; a hidden one needs none.
    if hidden or not removed:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
