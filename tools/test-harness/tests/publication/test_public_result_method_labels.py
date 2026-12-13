"""Public row projection and closed validation tests for benchmark method labels and ranges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.output_check import (
    REPEATABILITY_FULL_STATE,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_NOT_STEADY,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
    PARTIAL_ESTIMATE_NOTE,
    SCALING_OUTSIDE_BAND_NOTE,
)

from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)

_DEFAULT_DURATIONS: tuple[tuple[int, ...], ...] = (
    (10_000_000_000, 10_050_000_000, 10_100_000_000),
    (10_020_000_000, 10_060_000_000, 10_120_000_000),
    (10_010_000_000, 10_070_000_000, 10_090_000_000),
)


@dataclass(frozen=True, slots=True)
class _ForwardFixtureSpec:
    outcome: str = "scored"
    limit_reason: str | None = None
    interval_durations: tuple[tuple[int, ...], ...] = _DEFAULT_DURATIONS
    warm_end: str = "stable"
    scaling_status: str = "within_band"
    scaling_ratio: str = "2.0000"


@dataclass(frozen=True, slots=True)
class _TrainFixtureSpec:
    digests: tuple[str, ...]
    completed_steps: tuple[int, ...]
    declared_repeatable: bool
    outcome: str = "scored"
    limit_reason: str | None = None
    interval_durations: tuple[tuple[int, ...], ...] = _DEFAULT_DURATIONS
    warm_end: str = "stable"


def _build_start_records(
    interval_durations: tuple[tuple[int, ...], ...],
    *,
    warm_end: str,
    limit_reason: str | None,
) -> tuple[list[JsonValue], list[JsonValue]]:
    start_entries: list[JsonValue] = []
    intervals: list[JsonValue] = []
    for ordinal, group in enumerate(interval_durations):
        ordered = sorted(group)
        median_ns = str(ordered[len(ordered) // 2]) if ordered else None
        start_entries.append({"start_ordinal": ordinal, "median_ns": median_ns})
        intervals.append(
            {
                "sample": {
                    "session_time_budget": {
                        "measured_work_count": 1,
                        "measured_duration_ns": group[0] if group else None,
                        "measured_intervals_ns": list(group),
                        "warm_end": warm_end,
                        "warm_stable": warm_end == "stable",
                        "stop": limit_reason or "policy_complete",
                        "over_time_budget": (
                            limit_reason if limit_reason == "scored_run_budget_seconds" else None
                        ),
                    }
                }
            }
        )
    return start_entries, intervals


def _multi_start_forward_bundle(
    spec: _ForwardFixtureSpec = _ForwardFixtureSpec(),
) -> tuple[str, str, JsonObject, JsonObject]:
    plan_id, _profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    profile = "diagnostic_network_2_batch16384_existing_2a_streams"
    report["plan_id"] = f"{plan_id}-{profile}"
    all_estimates = [str(dur) for group in spec.interval_durations for dur in group]
    start_entries, intervals = _build_start_records(
        spec.interval_durations, warm_end=spec.warm_end, limit_reason=spec.limit_reason
    )
    params = require_object(raw["measurement_parameters"], "parameters")
    params["sampling"] = {"interval_count": 9}
    params["session_time_budget"] = {
        "target_duration_ns": 10_000_000_000,
        "scored_run_budget_seconds": 600,
        "point_wall_time_limit_seconds": 5400,
    }
    raw["forward_session"] = {
        "outcome": spec.outcome,
        "limit_reason": spec.limit_reason,
        "calibration": {
            "sample": {
                "session_time_budget": {
                    "calibrated_work_count": 1,
                    "warm_end": spec.warm_end,
                    "over_time_budget": None,
                    "runs": [
                        {"phase": "calibration", "work_count": 1, "duration_ns": 5_000_000_000},
                        {"phase": "calibration", "work_count": 2, "duration_ns": 10_000_000_000},
                    ],
                }
            }
        },
        "intervals": intervals,
    }
    ordered_all = sorted(int(item) for item in all_estimates)
    report["interval_estimates_ns_per_forward"] = list[JsonValue](all_estimates)
    report["inference_speed"] = {
        "status": "observed",
        "median_ns": str(ordered_all[len(ordered_all) // 2]),
        "minimum_ns": str(ordered_all[0]),
        "maximum_ns": str(ordered_all[-1]),
    }
    report["start_schedule_summary"] = {"starts": start_entries}
    report["scaling_check"] = {
        "check": "scaling_check",
        "band": {"minimum_ratio": "1.8182", "maximum_ratio": "2.2000", "basis": "stable_ratio_max"},
        "smaller": {"work_count": 1, "duration_ns": 5_000_000_000},
        "larger": {"work_count": 2, "duration_ns": 10_000_000_000},
        "ratio": spec.scaling_ratio,
        "status": spec.scaling_status,
    }
    return plan_id, profile, raw, report


def _build_repeatability_observation(spec: _TrainFixtureSpec) -> JsonObject:
    grouped: dict[int, list[str]] = {}
    for steps, digest in zip(spec.completed_steps, spec.digests, strict=True):
        grouped.setdefault(steps, []).append(digest)
    step_groups: list[JsonValue] = []
    comparable_count = 0
    mismatch = False
    for steps, group_digests in sorted(grouped.items()):
        comparable = len(group_digests) >= len(("first", "second"))
        all_match = len(set(group_digests)) <= 1
        if comparable:
            comparable_count += len(group_digests)
            mismatch = mismatch or (not all_match)
        step_groups.append(
            {
                "completed_total_work": steps,
                "start_count": len(group_digests),
                "comparable": comparable,
                "all_match": all_match if comparable else None,
                "final_state_digests": list(group_digests),
            }
        )
    comparison_status = (
        "not_assessed"
        if comparable_count < len(("first", "second"))
        else ("mismatch" if mismatch else "matched")
    )
    return {
        "declared_repeatable": spec.declared_repeatable,
        "digest_scope": "final_state",
        "final_state_digests": list(spec.digests),
        "comparable_start_count": comparable_count,
        "comparison_status": comparison_status,
        "step_groups": step_groups,
        "all_match": None if comparison_status == "not_assessed" else (not mismatch),
        "mismatch_observed": mismatch,
    }


def _multi_start_training_bundle(
    spec: _TrainFixtureSpec,
) -> tuple[str, str, JsonObject, JsonObject]:
    _plan_id, _profile, raw, report = _controlled_bundle_documents(root=ROOT, training=True)
    route_id, profile = "cpp-hip", "network_2_batch16384_adamw32"
    report["plan_id"] = f"{route_id}-training-{profile}"
    all_estimates = [str(dur) for group in spec.interval_durations for dur in group]
    start_entries, intervals = _build_start_records(
        spec.interval_durations, warm_end=spec.warm_end, limit_reason=spec.limit_reason
    )
    params = require_object(raw["measurement_parameters"], "parameters")
    params["sampling"] = {"interval_count": 9}
    params["session_time_budget"] = {
        "target_duration_ns": 10_000_000_000,
        "scored_run_budget_seconds": 900,
        "point_wall_time_limit_seconds": 5400,
    }
    raw["train_session"] = {
        "outcome": spec.outcome,
        "limit_reason": spec.limit_reason,
        "calibration": {
            "sample": {"session_time_budget": {"warm_end": spec.warm_end, "over_time_budget": None}}
        },
        "intervals": intervals,
        "repeatability_observation": _build_repeatability_observation(spec),
    }
    ordered_all = sorted(int(item) for item in all_estimates)
    report["interval_estimates_ns_per_step"] = list[JsonValue](all_estimates)
    if ordered_all:
        report["training_speed"] = {
            "status": "observed",
            "median_ns": str(ordered_all[len(ordered_all) // 2]),
            "minimum_ns": str(ordered_all[0]),
            "maximum_ns": str(ordered_all[-1]),
        }
    report["start_schedule_summary"] = {"starts": start_entries}
    return route_id, profile, raw, report


def _extract_times_from_report(rep: JsonObject) -> JsonObject:
    raw_prec = rep.get("precision")
    spread = (
        {"range_over_median": require_object(raw_prec, "prec")["range_over_median"]}
        if isinstance(raw_prec, dict)
        else None
    )
    return {
        "median_step_ns": require_object(rep["training_speed"], "speed")["median_ns"],
        "spread": spread,
        "step_estimates_ns": rep["interval_estimates_ns_per_step"],
    }


@pytest.mark.parametrize(
    ("direction", "ratio"),
    [
        pytest.param("below_band", "1.6710", id="below-band"),
        pytest.param("above_band", "2.4100", id="above-band"),
    ],
)
def test_should_export_outside_doubling_band_as_preview_with_label_when_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, direction: str, ratio: str
) -> None:
    # Given: a complete steady forward bundle whose doubling ratio fell below or above the band.
    bundle = tmp_path / f"scaling-{direction}"
    plan_id, profile, raw, report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(scaling_status=direction, scaling_ratio=ratio)
    )
    report["reason"] = f"inference_numerics_not_verified; scaling_check_{direction}"
    report["precision"] = {
        "satisfies_precision_rule": True,
        "all_estimates_positive": True,
        "range_over_median": "0.012",
        "rule": {"maximum_ratio": "0.10"},
    }
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting the bundle as a public forward row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the row keeps its time, range, start medians, label, and scaling check_note.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["labels"] == [LABEL_OUTSIDE_DOUBLING_BAND]
    assert measurements["check_note"] == {
        "code": SCALING_OUTSIDE_BAND_NOTE,
        "direction": direction,
        "ratio": ratio,
        "minimum_ratio": "1.8182",
        "maximum_ratio": "2.2000",
    }
    assert measurements["minimum"] == "10000000000"
    assert measurements["maximum"] == "10120000000"
    assert len(require_array(measurements["start_medians"], "start_medians")) == len(
        ("start1", "start2", "start3")
    )


def test_should_export_unsteady_and_warmup_labels_keeping_time_and_range_when_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: complete forward bundles that are unsteady, warm-up unsettled, and warm-up time-capped.
    unsteady_bundle = tmp_path / "unsteady"
    plan_id, profile, raw, report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(outcome="scored_unqualified", warm_end="not_stable_at_maximum")
    )
    report["precision"] = {
        "satisfies_precision_rule": False,
        "all_estimates_positive": True,
        "range_over_median": "0.150",
        "rule": {"maximum_ratio": "0.10"},
    }
    report["reason"] = (
        "inference_numerics_not_verified; precision_not_satisfied; "
        "range_over_median_0.150_above_maximum_ratio_0.10; scored_unqualified; warmup_unsettled"
    )
    _install_bundle_fixture(monkeypatch, unsteady_bundle, raw, report)
    unsteady_row = public_forward_result_row(
        ForwardResultRequest(ROOT, profile, plan_id, unsteady_bundle)
    )
    capped_bundle = tmp_path / "capped"
    plan_id, profile, capped_raw, capped_report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(outcome="scored_unqualified", warm_end="warm_time_cap")
    )
    capped_report["precision"] = {
        "satisfies_precision_rule": True,
        "all_estimates_positive": True,
        "range_over_median": "0.020",
        "rule": {"maximum_ratio": "0.10"},
    }
    capped_report["reason"] = (
        "inference_numerics_not_verified; scored_unqualified; warmup_cut_by_time_cap"
    )
    _install_bundle_fixture(monkeypatch, capped_bundle, capped_raw, capped_report)
    # When: projecting both bundles into public forward rows.
    capped_row = public_forward_result_row(
        ForwardResultRequest(ROOT, profile, plan_id, capped_bundle)
    )
    # Then: both keep their median, range, and start medians with exact canonical labels.
    unsteady_m = require_object(unsteady_row["measurements"], "unsteady measurements")
    capped_m = require_object(capped_row["measurements"], "capped measurements")
    assert unsteady_row["outcome"] == "preview"
    assert unsteady_m["labels"] == [LABEL_NOT_STEADY, LABEL_WARMUP_DID_NOT_SETTLE]
    assert unsteady_m["minimum"] == "10000000000" and unsteady_m["maximum"] == "10120000000"
    assert capped_row["outcome"] == "preview"
    assert capped_m["labels"] == [LABEL_WARMUP_CUT_BY_TIME_CAP]


def test_should_export_partial_estimate_and_omit_single_interval_range_when_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a 7-of-9 partial training point and a 1-of-9 partial forward point stopped by budget.
    trn_bundle = tmp_path / "partial-train"
    route_id, trn_profile, trn_raw, trn_report = _multi_start_training_bundle(
        _TrainFixtureSpec(
            digests=("a" * 64, "a" * 64, "b" * 64),
            completed_steps=(100, 100, 70),
            declared_repeatable=True,
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=(
                (140_000_000_000, 141_000_000_000, 142_000_000_000),
                (139_000_000_000, 140_000_000_000, 141_000_000_000),
                (143_000_000_000,),
            ),
        )
    )
    trn_report["precision"] = None
    trn_report["reason"] = (
        "training_numerics_not_verified; scored_outside_plan_limits; "
        "limit_scored_run_budget_seconds; measured_intervals_7_of_9"
    )
    _install_bundle_fixture(monkeypatch, trn_bundle, trn_raw, trn_report)
    monkeypatch.setattr(
        "kamerton_benchmark.publication.public_rows.export.extract_training_step_times",
        lambda rep: {
            "median_step_ns": require_object(rep["training_speed"], "speed")["median_ns"],
            "spread": None,
            "step_estimates_ns": rep["interval_estimates_ns_per_step"],
        },
    )
    trn_row = public_training_result_row(
        TrainingResultRequest(ROOT, trn_bundle, route_id, trn_profile)
    )
    fwd_bundle = tmp_path / "partial-one"
    plan_id, fwd_profile, fwd_raw, fwd_report = _multi_start_forward_bundle(
        _ForwardFixtureSpec(
            outcome="scored_outside_plan_limits",
            limit_reason="scored_run_budget_seconds",
            interval_durations=((650_000_000_000,),),
        )
    )
    fwd_report["precision"] = None
    fwd_report["reason"] = (
        "inference_numerics_not_verified; scored_outside_plan_limits; "
        "limit_scored_run_budget_seconds; measured_intervals_1_of_9"
    )
    _install_bundle_fixture(monkeypatch, fwd_bundle, fwd_raw, fwd_report)
    # When: exporting both partial bundles.
    fwd_row = public_forward_result_row(
        ForwardResultRequest(ROOT, fwd_profile, plan_id, fwd_bundle)
    )
    # Then: both carry partial label, null spread, and range only when >= 2 intervals completed.
    trn_m = require_object(trn_row["measurements"], "training partial measurements")
    assert trn_row["outcome"] == "preview"
    assert trn_m["spread_range_over_median"] is None
    assert trn_m["labels"] == [LABEL_PARTIAL]
    assert trn_m["check_note"] == {
        "code": PARTIAL_ESTIMATE_NOTE,
        "completed_intervals": 7,
        "planned_intervals": 9,
        "stop_limit": "scored_run_budget_seconds",
        "budget_seconds": 900,
    }
    assert trn_m["minimum"] == "139000000000" and trn_m["maximum"] == "143000000000"
    assert require_object(trn_row["output_check"], "output_check")["repeatability"] == {
        "status": "matched",
        "scope": REPEATABILITY_FULL_STATE,
        "repeat_count": 2,
    }
    fwd_m = require_object(fwd_row["measurements"], "forward partial measurements")
    assert fwd_m["spread_range_over_median"] is None
    assert fwd_m["labels"] == [LABEL_PARTIAL]
    assert "minimum" not in fwd_m and "maximum" not in fwd_m
