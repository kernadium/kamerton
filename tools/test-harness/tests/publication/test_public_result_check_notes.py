"""Exact-condition admission and refusal tests for not-assessable preview check notes."""

from __future__ import annotations

from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.validation import (
    SCALING_NOT_ASSESSED_NOTE,
    WARMUP_NOT_ASSESSED_NOTE,
    validate_public_result,
)
from kamerton_benchmark.repeatability.assessment import apply_report_repeatability

from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)
from publication.test_repeatability_code_defects import _attach_fingerprints


def _single_forward_bundle(interval_count: int = 8) -> tuple[str, str, JsonObject, JsonObject]:
    plan_id, profile, raw, report = _controlled_bundle_documents(root=ROOT, training=False)
    profile = "diagnostic_network_2_batch16384_existing_2a_streams"
    report["plan_id"] = f"{plan_id}-{profile}"
    report["reason"] = "inference_numerics_not_verified; scaling_check_not_assessed"
    report["precision"] = {"satisfies_precision_rule": True, "range_over_median": "0.042"}
    report["scaling_check"] = {
        "check": "scaling_check",
        "band": {"minimum_ratio": "1.8182", "maximum_ratio": "2.2000", "basis": "stable_ratio_max"},
        "smaller": None,
        "larger": None,
        "ratio": None,
        "status": "not_assessed",
    }
    parameters = require_object(raw["measurement_parameters"], "measurement_parameters")
    parameters["sampling"] = {"interval_count": interval_count}
    parameters["session_time_budget"] = {"target_duration_ns": 1_000_000_000}
    raw["forward_session"] = {
        "outcome": "scored",
        "limit_reason": None,
        "calibration": {
            "sample": {
                "session_time_budget": {
                    "calibrated_work_count": 1,
                    "warm_end": "stable",
                    "over_time_budget": None,
                    "runs": [
                        {"phase": "warm", "work_count": 1, "duration_ns": 6_500_000_000},
                        {"phase": "calibration", "work_count": 1, "duration_ns": 6_600_000_000},
                    ],
                }
            }
        },
        "intervals": [
            {
                "sample": {
                    "session_time_budget": {
                        "measured_work_count": 1,
                        "warm_end": "stable",
                        "stop": "policy_complete",
                        "over_time_budget": None,
                    }
                }
            }
            for _ in range(interval_count)
        ],
    }
    return plan_id, profile, raw, report


def _slow_training_bundle(interval_count: int = 8) -> tuple[str, str, JsonObject, JsonObject]:
    route_id, profile, raw, report = _controlled_bundle_documents(root=ROOT, training=True)
    report["reason"] = "training_numerics_not_verified; scored_unqualified"
    report["precision"] = {
        "satisfies_precision_rule": True,
        "range_over_median": "0.016859",
    }
    parameters = require_object(raw["measurement_parameters"], "measurement_parameters")
    parameters["sampling"] = {"interval_count": interval_count}
    parameters["session_time_budget"] = {"warm_maximum_ns": 30_000_000_000}
    raw["train_session"] = {
        "outcome": "scored_unqualified",
        "limit_reason": None,
        "frozen": {"W": 1, "R_warm": 1, "N": 1, "L": 15},
        "finish_growth_check": {"status": "not_applicable_single_step"},
        "repeatability_observation": {"mismatch_observed": False, "all_match": True},
        "calibration": {
            "sample": {
                "session_time_budget": {
                    "slow_single_step_mode": True,
                    "warm_end": "not_stable_at_maximum",
                    "warm_rounds_ns": [46_840_144_332],
                    "over_time_budget": None,
                }
            }
        },
        "intervals": [
            {
                "sample": {
                    "session_time_budget": {
                        "slow_single_step_mode": True,
                        "warm_end": "replayed_calibration_count",
                        "warm_round_count": 1,
                        "warm_round_work_count": 1,
                        "measured_work_count": 1,
                        "stop": "policy_complete",
                        "over_time_budget": None,
                        "runs": [
                            {"phase": "warm", "work_count": 1, "duration_ns": 46_900_000_000},
                            {"phase": "measured", "work_count": 1, "duration_ns": 46_400_000_000},
                        ],
                    }
                }
            }
            for _ in range(interval_count)
        ],
    }
    return route_id, profile, raw, report


def test_should_export_scaling_note_when_single_forward_exceeds_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified forward bundle whose single forward exceeds the timing window.
    bundle = tmp_path / "single-forward-bundle"
    plan_id, profile, raw, report = _single_forward_bundle()
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting the bundle as a public forward preview row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the row exports as preview carrying the closed scaling-not-assessed check note.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["check_note"] == {"code": SCALING_NOT_ASSESSED_NOTE}


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("below-band", id="scaling-below-band"),
        pytest.param("below-window", id="single-forward-below-target-duration"),
        pytest.param("work-count-two", id="calibration-work-count-not-one"),
        pytest.param("warm-unstable", id="scored-interval-warm-not-stable"),
        pytest.param("precision-failed", id="precision-rule-failed"),
        pytest.param("interval-count-mismatch", id="interval-count-below-configured"),
    ],
)
def test_should_refuse_scaling_note_when_any_single_forward_invariant_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: a forward bundle failing one invariant for scaling_check_not_assessed admission.
    bundle = tmp_path / f"single-forward-{defect}"
    plan_id, profile, raw, report = _single_forward_bundle()
    fs = require_object(raw["forward_session"], "forward_session")
    cal = require_object(require_object(fs["calibration"], "cal")["sample"], "sample")[
        "session_time_budget"
    ]
    if defect == "below-band":
        report["reason"] = "inference_numerics_not_verified; scaling_check_below_band"
        require_object(report["scaling_check"], "scaling")["status"] = "below_band"
    elif defect == "below-window":
        require_object(cal, "cal")["runs"] = [
            {"phase": "calibration", "work_count": 1, "duration_ns": 500_000_000}
        ]
    elif defect == "work-count-two":
        require_object(cal, "cal")["calibrated_work_count"] = 2
    elif defect == "warm-unstable":
        first = require_array(fs["intervals"], "intervals")[0]
        budget = require_object(
            require_object(require_object(first, "int")["sample"], "sample")["session_time_budget"],
            "budget",
        )
        budget["warm_end"] = "maximum_time"
    elif defect == "interval-count-mismatch":
        fs["intervals"] = require_array(fs["intervals"], "intervals")[:-1]
    else:
        require_object(report["precision"], "precision")["satisfies_precision_rule"] = False
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: exporting the defective forward bundle under strict preview checks.
    with pytest.raises(BenchmarkError, match="not covered by preview label") as error_info:
        public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: strict export refuses without emitting a preview number.
    assert error_info.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def _single_forward_bundle_with_starts(
    counts: tuple[int, ...] | None,
) -> tuple[str, str, JsonObject, JsonObject]:
    plan_id, profile, raw, report = _single_forward_bundle(interval_count=3)
    if counts is not None:
        _attach_fingerprints(
            raw,
            session_key="forward_session",
            verb="forward",
            digests=("a" * 64,) * 3,
            counts=counts,
        )
    raw["report_kind"] = "benchmark"
    apply_report_repeatability(report, raw)
    assert "repeatability_not_assessed" in str(report["reason"]).split("; ")
    return plan_id, profile, raw, report


def test_should_keep_scaling_note_when_single_forward_point_has_a_verified_lone_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a single-forward bundle whose three starts gave equal outputs, but whose middle
    # start warmed up one forward longer, so it has no equal-work start to be compared with.
    bundle = tmp_path / "single-forward-lone-start"
    plan_id, profile, raw, report = _single_forward_bundle_with_starts((2, 3, 2))
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting the bundle as a public forward preview row.
    row = public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the scaling note stays and the lone start adds no label.
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["check_note"] == {"code": SCALING_NOT_ASSESSED_NOTE}
    assert "labels" not in measurements
    validate_public_result(row, root=ROOT)


def test_should_refuse_single_forward_point_when_start_evidence_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: the same single-forward bundle without repeatability fingerprints, so no lone
    # start stands behind its not_assessed status.
    bundle = tmp_path / "single-forward-no-evidence"
    plan_id, profile, raw, report = _single_forward_bundle_with_starts(None)
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: exporting the forward bundle under strict preview checks.
    with pytest.raises(BenchmarkError, match="not covered by preview label") as error_info:
        public_forward_result_row(ForwardResultRequest(ROOT, profile, plan_id, bundle))
    # Then: the scaling note never covers the missing repeatability evidence.
    assert "repeatability_not_assessed" in str(error_info.value)


def test_should_match_configured_session_count_when_plan_differs_from_eight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: forward and training bundles whose plan configures 4 sessions instead of 8.
    fwd_bundle = tmp_path / "fwd-four"
    plan_id, fwd_profile, fwd_raw, fwd_report = _single_forward_bundle(interval_count=4)
    _install_bundle_fixture(monkeypatch, fwd_bundle, fwd_raw, fwd_report)
    trn_bundle = tmp_path / "trn-four"
    route_id, trn_profile, trn_raw, trn_report = _slow_training_bundle(interval_count=4)
    # When: exporting both bundles against their configured 4-session plan.
    fwd_row = public_forward_result_row(
        ForwardResultRequest(ROOT, fwd_profile, plan_id, fwd_bundle)
    )
    _install_bundle_fixture(monkeypatch, trn_bundle, trn_raw, trn_report)
    trn_row = public_training_result_row(
        TrainingResultRequest(ROOT, trn_bundle, route_id, trn_profile)
    )
    # Then: both notes export cleanly because observed intervals match configured interval_count.
    assert require_object(fwd_row["measurements"], "m")["check_note"] == {
        "code": SCALING_NOT_ASSESSED_NOTE
    }
    assert require_object(trn_row["measurements"], "m")["check_note"] == {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": 30,
        "discarded_warm_steps": 1,
    }


def test_should_export_warmup_note_when_slow_single_step_training_is_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a verified slow single-step training bundle (W=N=R_warm=1, step > 30 s, spread <= 10%).
    bundle = tmp_path / "slow-training-bundle"
    route_id, profile, raw, report = _slow_training_bundle()
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: projecting the bundle as a public training preview row.
    row = public_training_result_row(TrainingResultRequest(ROOT, bundle, route_id, profile))
    # Then: the row exports as preview carrying the closed warm-up-not-assessed check note.
    assert row["outcome"] == "preview"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["check_note"] == {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": 30,
        "discarded_warm_steps": 1,
    }


@pytest.mark.parametrize(
    "defect",
    [
        pytest.param("below-threshold", id="calibration-step-under-30s"),
        pytest.param("missing-warm-step", id="scored-session-missing-discarded-warm-step"),
        pytest.param("precision-failed", id="precision-rule-failed"),
        pytest.param("finish-growth", id="finish-growth-not-assessed"),
        pytest.param("repeatability-mismatch", id="repeatability-mismatched"),
        pytest.param("limit-reason", id="point-hit-limit-reason"),
        pytest.param("interval-count-mismatch", id="interval-count-below-configured"),
    ],
)
def test_should_refuse_warmup_note_when_any_slow_training_invariant_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    # Given: a slow training bundle missing one replayed-evidence invariant for warm-up allowance.
    bundle = tmp_path / f"slow-training-{defect}"
    route_id, profile, raw, report = _slow_training_bundle()
    ts = require_object(raw["train_session"], "train_session")
    cal = require_object(require_object(ts["calibration"], "cal")["sample"], "sample")[
        "session_time_budget"
    ]
    if defect == "below-threshold":
        require_object(cal, "cal")["warm_rounds_ns"] = [15_000_000_000]
    elif defect == "missing-warm-step":
        first = require_array(ts["intervals"], "intervals")[0]
        budget = require_object(
            require_object(require_object(first, "int")["sample"], "sample")["session_time_budget"],
            "budget",
        )
        budget["runs"] = [{"phase": "measured", "work_count": 1, "duration_ns": 46_400_000_000}]
    elif defect == "precision-failed":
        require_object(report["precision"], "precision")["satisfies_precision_rule"] = False
    elif defect == "finish-growth":
        require_object(ts["finish_growth_check"], "growth")["status"] = "not_assessed"
    elif defect == "repeatability-mismatch":
        require_object(ts["repeatability_observation"], "rep")["mismatch_observed"] = True
    elif defect == "interval-count-mismatch":
        ts["intervals"] = require_array(ts["intervals"], "intervals")[:-1]
    else:
        ts["limit_reason"] = "wall_time_seconds"
    _install_bundle_fixture(monkeypatch, bundle, raw, report)
    # When: exporting the defective slow training bundle under strict preview checks.
    with pytest.raises(BenchmarkError, match="not covered by preview label") as error_info:
        public_training_result_row(TrainingResultRequest(ROOT, bundle, route_id, profile))
    # Then: strict export refuses without emitting a preview number.
    assert error_info.value.code == "BENCH_PUBLICATION_INELIGIBLE"


def test_should_reject_misplaced_check_notes_when_validating_public_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: valid forward and training rows whose preview check notes are swapped or extended.
    fwd_bundle = tmp_path / "fwd"
    plan_id, fwd_profile, fwd_raw, fwd_report = _single_forward_bundle()
    _install_bundle_fixture(monkeypatch, fwd_bundle, fwd_raw, fwd_report)
    fwd_row = public_forward_result_row(
        ForwardResultRequest(ROOT, fwd_profile, plan_id, fwd_bundle)
    )
    trn_bundle = tmp_path / "trn"
    route_id, trn_profile, trn_raw, trn_report = _slow_training_bundle()
    _install_bundle_fixture(monkeypatch, trn_bundle, trn_raw, trn_report)
    trn_row = public_training_result_row(
        TrainingResultRequest(ROOT, trn_bundle, route_id, trn_profile)
    )
    # When: validating swapped cross-operation notes and a note carrying an extra field.
    require_object(fwd_row["measurements"], "m")["check_note"] = {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": 30,
        "discarded_warm_steps": 1,
    }
    with pytest.raises(BenchmarkError, match="training-only") as fwd_err:
        validate_public_result(fwd_row, root=ROOT)
    require_object(trn_row["measurements"], "m")["check_note"] = {"code": SCALING_NOT_ASSESSED_NOTE}
    with pytest.raises(BenchmarkError, match="forward-only") as trn_err:
        validate_public_result(trn_row, root=ROOT)
    require_object(trn_row["measurements"], "m")["check_note"] = {
        "code": WARMUP_NOT_ASSESSED_NOTE,
        "warm_threshold_seconds": 30,
        "discarded_warm_steps": 1,
        "free_text": "forbidden",
    }
    with pytest.raises(BenchmarkError, match=r"unexpected|extra|exact|fields") as extra_err:
        validate_public_result(trn_row, root=ROOT)
    # Then: every misplaced or unreviewed check note is refused fail-closed.
    assert fwd_err.value.code == "BENCH_PUBLIC_RESULT"
    assert trn_err.value.code == "BENCH_PUBLIC_RESULT"
    assert extra_err.value.code == "BENCH_SCHEMA_FIELDS"
