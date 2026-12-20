"""Docs-site results projection tests for benchmark method labels, ranges, and escalations."""

from __future__ import annotations

from pathlib import Path

from kamerton_benchmark.jsonio import JsonObject, canonical_json_bytes
from kamerton_benchmark.publication.public_rows.output_check import (
    REPEATABILITY_FULL_STATE,
    REPEATABILITY_WEIGHTS_ONLY,
    forward_output_check,
    training_output_check,
)
from kamerton_benchmark.publication.public_rows.routes import (
    public_route_document,
    resolve_public_route,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_NOT_STEADY,
    LABEL_OUTSIDE_DOUBLING_BAND,
    LABEL_PARTIAL,
    LABEL_STARTS_DIFFERENT_RESULTS,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
    PARTIAL_ESTIMATE_NOTE,
    SCALING_OUTSIDE_BAND_NOTE,
)
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results

from tools.quality.tests.docs_site.results.test_preview_results import (
    ROOT,
    _document,
    _pin,
    _put,
    checkout,
)

__all__ = ["checkout"]

_UNCHECKED_FORWARD = forward_output_check(
    outcome="not_checked",
    reason_code="no_reference_answer_for_this_plan",
    tolerance_status=None,
)


def _make_row(
    *,
    plan_id: str,
    profile_id: str,
    operation: str,
    measurements: JsonObject,
    output_check: JsonObject,
) -> JsonObject:
    route = resolve_public_route(ROOT, plan_id)
    doc = _document()
    doc["profile_id"] = profile_id
    doc["operation"] = operation
    doc["route"] = public_route_document(route)
    doc["measurements"] = measurements
    doc["output_check"] = output_check
    if not route.ranked and operation != "forward":
        doc["training_label"] = "trained weights, not complete optimizer state"
    return doc


def _forward_label_rows() -> tuple[JsonObject, ...]:
    steady = _make_row(
        plan_id="cpp-hip-forward-session",
        profile_id="diagnostic_network_2_batch1_existing_2a_streams",
        operation="forward",
        measurements={
            "median": "350000",
            "minimum": "345000",
            "maximum": "355000",
            "unit": "ns/forward",
            "repeat_count": 9,
            "spread_range_over_median": "0.0285",
            "start_medians": ["348000", "350000", "352000"],
        },
        output_check=_UNCHECKED_FORWARD,
    )
    unsteady = _make_row(
        plan_id="cpp-hip-forward-session",
        profile_id="diagnostic_network_2_batch16384_existing_2a_streams",
        operation="forward",
        measurements={
            "median": "230900000",
            "minimum": "210000000",
            "maximum": "255000000",
            "unit": "ns/forward",
            "repeat_count": 9,
            "spread_range_over_median": "0.1948",
            "start_medians": ["215000000", "230900000", "248000000"],
            "labels": [LABEL_NOT_STEADY, LABEL_WARMUP_DID_NOT_SETTLE],
        },
        output_check=_UNCHECKED_FORWARD,
    )
    outside = _make_row(
        plan_id="cpp-kokkos-forward-session",
        profile_id="diagnostic_network_2_batch1_existing_2a_streams",
        operation="forward",
        measurements={
            "median": "410000",
            "minimum": "405000",
            "maximum": "415000",
            "unit": "ns/forward",
            "repeat_count": 9,
            "spread_range_over_median": "0.024",
            "start_medians": ["408000", "410000", "412000"],
            "labels": [LABEL_OUTSIDE_DOUBLING_BAND],
            "check_note": {
                "code": SCALING_OUTSIDE_BAND_NOTE,
                "direction": "below_band",
                "ratio": "1.6710",
                "minimum_ratio": "1.8182",
                "maximum_ratio": "2.2000",
            },
        },
        output_check=_UNCHECKED_FORWARD,
    )
    return steady, unsteady, outside


def _partial_note(completed: int) -> JsonObject:
    return {
        "code": PARTIAL_ESTIMATE_NOTE,
        "completed_intervals": completed,
        "planned_intervals": 9,
        "stop_limit": "scored_run_budget_seconds",
        "budget_seconds": 900,
    }


def _training_label_rows() -> tuple[JsonObject, ...]:
    partial_seven = _make_row(
        plan_id="cpp-kokkos-forward-session",
        profile_id="network_2_batch16384_adamw32",
        operation="ordinary_train_session_completed_work_v1",
        measurements={
            "median": "140000000000",
            "minimum": "138000000000",
            "maximum": "142000000000",
            "unit": "ns/training-step",
            "repeat_count": 7,
            "spread_range_over_median": None,
            "start_medians": ["139000000000", "140000000000", "141000000000"],
            "labels": [LABEL_PARTIAL],
            "check_note": _partial_note(7),
        },
        output_check=training_output_check(
            repeatability={
                "status": "not_assessed",
                "scope": REPEATABILITY_FULL_STATE,
                "repeat_count": 0,
            }
        ),
    )
    capped_and_mismatch = _make_row(
        plan_id="cpp-hip-forward-session",
        profile_id="network_2_batch16384_adamw32",
        operation="ordinary_train_session_completed_work_v1",
        measurements={
            "median": "46400000000",
            "minimum": "45800000000",
            "maximum": "47100000000",
            "unit": "ns/training-step",
            "repeat_count": 9,
            "spread_range_over_median": "0.028",
            "start_medians": ["46000000000", "46400000000", "46800000000"],
            "labels": [LABEL_WARMUP_CUT_BY_TIME_CAP, LABEL_STARTS_DIFFERENT_RESULTS],
        },
        output_check=training_output_check(
            repeatability={
                "status": "mismatched",
                "scope": REPEATABILITY_FULL_STATE,
                "repeat_count": 3,
                "declared_repeatable": True,
            }
        ),
    )
    weights_partial = _make_row(
        plan_id="pytorch_rocm_bf16",
        profile_id="network_2_batch16384_adamw32",
        operation="ordinary_train_session_completed_work_v1",
        measurements={
            "median": "12340000000",
            "unit": "ns/training-step",
            "repeat_count": 1,
            "spread_range_over_median": None,
            "start_medians": ["12340000000"],
            "labels": [LABEL_PARTIAL],
            "check_note": _partial_note(1),
        },
        output_check=training_output_check(
            repeatability={
                "status": "not_assessed",
                "scope": REPEATABILITY_WEIGHTS_ONLY,
                "repeat_count": 0,
            }
        ),
    )
    return partial_seven, capped_and_mismatch, weights_partial


def test_should_render_all_six_method_labels_ranges_and_ranking_flags_when_projected(
    checkout: Path, v010_root: Path
) -> None:
    # Given: pinned preview rows covering steady ranked, all 6 labels, range >=2, and 1-interval.
    for row in (*_forward_label_rows(), *_training_label_rows()):
        _put(checkout, canonical_json_bytes(row))
    # When: projecting the pinned commit into PreviewResults and Markdown.
    projected = read_preview_results(v010_root, _pin(checkout))
    page = projected.markdown()
    # Then: every label renders verbatim, range shows for >=2 intervals, and labels stay unranked.
    assert (
        "0.350 ms per forward pass (range 0.345 ms to 0.355 ms) · 9 intervals, spread 2.9%" in page
    )
    assert "start medians: 0.348 ms, 0.350 ms, 0.352 ms" in page
    assert "not steady, warm-up did not settle (unranked)" in page
    assert "outside the doubling band (below band, ratio 1.6710, expected 1.8182 to 2.2000)" in page
    assert (
        "140.0 s per training step (range 138.0 s to 142.0 s) · partial (7 of 9 intervals) "
        "(stopped at 15-minute scored-run time limit) (unranked)"
    ) in page
    assert "warm-up cut by the time cap, starts gave different results (unranked)" in page
    assert "12.3 s per training step · partial (1 of 9 intervals)" in page
    assert (
        "Repeatability of final training state was not assessed (fewer than 2 comparable starts)."
        in page
    )
    assert (
        "Repeatability of final trained weights was not assessed "
        "(fewer than 2 comparable starts; optimizer state was not compared)."
    ) in page
    assert "std" not in page.casefold() and "standard deviation" not in page.casefold()
    by_key = {(row.identity.plan_id, row.identity.profile_id): row for row in projected.rows}
    assert (
        by_key[
            ("cpp-hip-forward-session", "diagnostic_network_2_batch1_existing_2a_streams")
        ].ranked_eligible
        is True
    )
    assert (
        by_key[
            ("cpp-hip-forward-session", "diagnostic_network_2_batch16384_existing_2a_streams")
        ].ranked_eligible
        is False
    )
    assert (
        by_key[
            ("cpp-kokkos-forward-session", "diagnostic_network_2_batch1_existing_2a_streams")
        ].ranked_eligible
        is False
    )
    assert (
        by_key[("cpp-kokkos-forward-session", "network_2_batch16384_adamw32")].ranked_eligible
        is False
    )
    assert (
        by_key[("cpp-hip-forward-session", "network_2_batch16384_adamw32")].ranked_eligible is False
    )
    assert any(
        entry.startswith("training_repeatability_mismatch:")
        and "C++ HIP" in entry
        and REPEATABILITY_FULL_STATE in entry
        for entry in projected.output_check_escalations
    )


def test_should_not_escalate_repeatability_mismatch_when_route_does_not_declare_repeatability(
    checkout: Path, v010_root: Path
) -> None:
    # Given: a training row with mismatched starts where declared_repeatable is absent (false).
    non_repeatable = _make_row(
        plan_id="cpp-kokkos-forward-session",
        profile_id="network_2_batch16384_adamw32",
        operation="ordinary_train_session_completed_work_v1",
        measurements={
            "median": "51200000000",
            "minimum": "50500000000",
            "maximum": "51900000000",
            "unit": "ns/training-step",
            "repeat_count": 9,
            "spread_range_over_median": "0.027",
            "start_medians": ["50800000000", "51200000000", "51600000000"],
            "labels": [LABEL_STARTS_DIFFERENT_RESULTS],
        },
        output_check=training_output_check(
            repeatability={
                "status": "mismatched",
                "scope": REPEATABILITY_FULL_STATE,
                "repeat_count": 3,
            }
        ),
    )
    _put(checkout, canonical_json_bytes(non_repeatable))
    pin = ResultsPin(checkout, _pin(checkout).revision)
    # When: projecting the pinned results commit.
    projected = read_preview_results(v010_root, pin)
    # Then: the row keeps its time and label (unranked) without adding an owner escalation.
    row = next(item for item in projected.rows if item.status == "preview")
    assert row.ranked_eligible is False
    assert "starts gave different results" in row.display
    assert projected.output_check_escalations == ()
    raw_results = projected.record()["results"]
    assert isinstance(raw_results, list)
    assert isinstance(raw_results[0], dict) and raw_results[0]["ranked_eligible"] is False
