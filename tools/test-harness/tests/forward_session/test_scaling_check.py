"""Twice the forward passes take about twice the time; outside the band the row is marked."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.forward_session.scaling_check import (
    ABOVE_BAND,
    BELOW_BAND,
    NOT_ASSESSED,
    apply_scaling_check,
    scaling_check,
    verify_scaling_check,
)
from kamerton_benchmark.forward_session.time_budget_replay import verify_time_budget_metadata
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue
from kamerton_benchmark.preview.preview_caveats import report_caveats

from .support import time_budget_parameters

_PARAMETERS: JsonObject = {"sampling": {"stable_ratio_max": "1.10"}}
_OBSERVED: JsonObject = {"status": "observed", "median_ns": "1000000"}
_WARM = ("warm", 8, 100_000_000)


def _metadata(*runs: tuple[str, int, int]) -> JsonObject:
    """A time-budget point whose calibration session ran these (phase, work, duration) RUNs."""
    rows: list[JsonValue] = [
        {"phase": phase, "work_count": work, "duration_ns": duration}
        for phase, work, duration in runs
    ]
    return {"calibration": {"sample": {"session_time_budget": {"runs": rows}}}}


def _doubled(larger_ns: int) -> JsonObject:
    """A calibration whose last two RUNs ran 16 and 32 warm forwards."""
    return _metadata(_WARM, ("calibration", 16, 500_000_000), ("calibration", 32, larger_ns))


@pytest.mark.parametrize(
    ("larger_ns", "status", "ratio", "labels"),
    [
        pytest.param(1_000_000_000, "within_band", "2.0000", [], id="twice-the-time"),
        pytest.param(510_000_000, "below_band", "1.0200", [BELOW_BAND], id="time-did-not-grow"),
        pytest.param(1_300_000_000, "above_band", "2.6000", [ABOVE_BAND], id="engine-slowed-down"),
    ],
)
def test_should_mark_the_row_and_keep_the_time_when_the_doubling_ratio_is_judged(
    larger_ns: int, status: str, ratio: str, labels: list[str]
) -> None:
    # Given: a point whose calibration doubled its work, with its scaling check recorded.
    metadata = _doubled(larger_ns)
    metadata["scaling_check"] = scaling_check(metadata, _PARAMETERS)
    failures: list[str] = []

    # When: the report's labels are derived.
    member = apply_scaling_check(metadata, failures)

    # Then: the ratio and band are recorded, the direction is labelled, and nothing is withheld.
    check = metadata["scaling_check"]
    assert isinstance(check, dict)
    assert (check["status"], check["ratio"], failures) == (status, ratio, labels)
    assert check["band"] == {
        "minimum_ratio": "1.8182",
        "maximum_ratio": "2.2000",
        "basis": "two divided and multiplied by the plan's warm-up stability ratio",
    }
    assert member == {"scaling_check": check}


def test_should_say_not_assessed_when_the_calibration_has_no_doubling() -> None:
    # Given: a calibration whose first warm-size RUN already reached the target duration.
    metadata = _metadata(_WARM, ("calibration", 8, 1_200_000_000))
    metadata["scaling_check"] = scaling_check(metadata, _PARAMETERS)
    failures: list[str] = []

    # When: the report's labels are derived.
    apply_scaling_check(metadata, failures)

    # Then: nothing is judged, and a plain label says the scaling was not checked.
    check = metadata["scaling_check"]
    assert isinstance(check, dict)
    assert (check["status"], check["ratio"], failures) == ("not_assessed", None, [NOT_ASSESSED])


def test_should_refuse_missing_scaling_check_when_report_or_replay_runs(tmp_path: Path) -> None:
    # Given: a forward point whose scaling_check member was deleted.
    metadata = _doubled(510_000_000)
    failures: list[str] = []

    # When: report derivation, check replay, and full metadata replay inspect the point.
    with pytest.raises(BenchmarkError, match="scaling_check") as report_refusal:
        apply_scaling_check(metadata, failures)
    with pytest.raises(BenchmarkError, match="scaling_check") as replay_refusal:
        verify_scaling_check(metadata, _PARAMETERS)

    full_metadata: JsonObject = {
        "policy": "session_time_budget",
        "outcome": "scored",
        "limit_reason": None,
        "calibration_counts": {},
        "calibration": metadata["calibration"],
        "frozen": None,
        "intervals": [],
        "scored_set_started": False,
        "scope_sha256": "a" * 64,
        "change_identities": [],
        "prior_measurements": [],
        "machine_setup": {},
        "initial_boundary": {},
        "attempt_id": "attempt-1",
        "queue_revision": 1,
        "history_head": None,
        "history_store_root": "/tmp",
        "started_ns": 1,
        "completed_ns": 2,
        "comparison": None,
    }
    raw: JsonObject = {
        "report_kind": "benchmark",
        "measurement_parameters": time_budget_parameters(),
        "forward_session": full_metadata,
    }
    with pytest.raises(BenchmarkError, match="scaling_check") as metadata_refusal:
        verify_time_budget_metadata(tmp_path, raw, {})

    # Then: all three refuse fail-closed rather than dropping the direction label.
    assert report_refusal.value.code == "BENCH_SESSION_REPLAY"
    assert replay_refusal.value.code == "BENCH_SESSION_REPLAY"
    assert metadata_refusal.value.code == "BENCH_SCHEMA_FIELDS"
    assert failures == []


@pytest.mark.parametrize(
    ("tampered", "accepted"),
    [
        pytest.param(False, True, id="recomputed"),
        pytest.param(True, False, id="ratio-edited"),
    ],
)
def test_should_replay_the_recorded_check_when_it_matches_its_calibration(
    tampered: bool, accepted: bool
) -> None:
    # Given: a retained point with its recorded scaling check, possibly edited afterwards.
    metadata = _doubled(510_000_000)
    check = scaling_check(metadata, _PARAMETERS)
    metadata["scaling_check"] = {**check, "ratio": "2.0000"} if tampered else check

    # When: replay recomputes it.
    if not accepted:
        with pytest.raises(BenchmarkError) as refusal:
            verify_scaling_check(metadata, _PARAMETERS)
        # Then: an edited record is refused.
        assert refusal.value.code == "BENCH_SESSION_REPLAY"
        return
    verify_scaling_check(metadata, _PARAMETERS)


@pytest.mark.parametrize(
    ("larger_ns", "words"),
    [
        pytest.param(
            510_000_000,
            "the time does not grow with the work (twice the forward passes took 1.0200 times "
            "as long; band 1.8182 to 2.2000)",
            id="below",
        ),
        pytest.param(
            1_300_000_000,
            "the engine slows down as the work grows (twice the forward passes took 2.6000 "
            "times as long; band 1.8182 to 2.2000)",
            id="above",
        ),
    ],
)
def test_should_show_the_time_and_name_the_direction_when_the_page_marks_a_row(
    larger_ns: int, words: str
) -> None:
    # Given: a report whose scaling check lies outside the band, with its observed time.
    metadata = _doubled(larger_ns)
    failures: list[str] = []
    check = scaling_check(metadata, _PARAMETERS)
    member = apply_scaling_check({"scaling_check": check}, failures)
    report: JsonObject = {"reason": "; ".join(failures), "inference_speed": _OBSERVED, **member}

    # When: its caveats are written.
    caveats = report_caveats(report)

    # Then: the time is not withheld, and the row names the direction with ratio and band.
    assert caveats == [words]
