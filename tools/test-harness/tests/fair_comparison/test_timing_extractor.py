"""Harness-observed training step-timing extractor and fail-closed refusal controls."""

from __future__ import annotations

import copy
from collections.abc import Callable

import pytest
from kamerton_benchmark.fair_comparison.timing_extractor import extract_training_step_times
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, JsonValue
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.train_session.parameters import TRAIN_SPEED_SCOPE
from training_timing.training_plan_support import stopped_train_session_metadata


def _scored_interval(
    ordinal: int, load_ns: int = 420_000_000, finish_ns: int = 15_000_000
) -> JsonObject:
    return {
        "position": {"stage": "score", "ordinal": ordinal},
        "counts": {
            "session_work_limit": 336,
            "warm_round_work_count": 16,
            "warm_round_count": 5,
            "measured_work_count": 256,
        },
        "sample": {
            "session_time_budget": {
                "warm_stable": True,
                "warm_slowdown": {"flagged": False},
                "load_to_ready_ns": load_ns,
                "finish_duration_ns": finish_ns,
                "measured_duration_ns": 320_000_000,
            }
        },
    }


def _valid_scored_training_report() -> JsonObject:
    return {
        "precision": {
            "median": "1250000",
            "minimum": "1240000",
            "maximum": "1260000",
            "range_over_median": "0.016",
            "satisfies_precision_rule": True,
        },
        "interval_estimates_ns_per_step": ["1250000"] * 8,
        "train_session": {
            "outcome": "scored",
            "frozen": {"W": 16, "R_warm": 5, "N": 256, "L": 336},
            "training_inputs": {
                "distinct_example_count": 245760,
                "batch_count": 15,
                "input_byte_count": 32444160,
            },
            "calibration": {
                "sample": {
                    "session_time_budget": {
                        "warm_end": "stable",
                        "warm_slowdown": {"flagged": False},
                    }
                }
            },
            "intervals": [_scored_interval(idx) for idx in range(8)],
            "finish_growth_check": {
                "status": "observed",
                "reference_finish_duration_ns": 14_500_000,
                "finish_growth_ratio": "0.0015625",
            },
        },
        "qualification": "unqualified",
        "reason": "training_numerics_not_verified",
        "timing_scope": SESSION_TIMING_SCOPE,
        "training_speed_scope": TRAIN_SPEED_SCOPE,
    }


def _valid_stopped_training_report() -> JsonObject:
    report = _valid_scored_training_report()
    report["precision"] = None
    report["interval_estimates_ns_per_step"] = []
    report["train_session"] = stopped_train_session_metadata()
    return report


def test_should_extract_train_session_completed_work_timing_when_report_is_valid() -> None:
    # Given: a scored train_session report and one stopped before freezing counts.
    scored_input = _valid_scored_training_report()
    stopped_input = _valid_stopped_training_report()

    # When: extracting training step times from both reports.
    scored = extract_training_step_times(scored_input)
    stopped = extract_training_step_times(stopped_input)

    # Then: scored carries exact frozen {W, R_warm, N, L}, warm-up, load_to_ready, and FINISH guard.
    assert (
        scored["label"]
        == "ordinary train session completed work, development diagnostic, not for publication"
    )
    assert scored["compile_and_warmup_separated"] is True
    assert scored["step_estimate_basis"] == "ordinary_train_session_completed_work_v1"
    assert scored["median_step_ns"] == "1250000"
    assert scored["spread"] == {
        "minimum_ns": "1240000",
        "maximum_ns": "1260000",
        "range_over_median": "0.016",
        "within_precision_rule": True,
    }
    assert scored["step_counts"] == {"W": 16, "R_warm": 5, "N": 256, "L": 336}
    assert scored["training_inputs"] == {
        "distinct_example_count": 245760,
        "batch_count": 15,
        "input_byte_count": 32444160,
    }
    assert scored["warmup"] == {
        "round_work_count": 16,
        "round_count": 5,
        "stable": True,
        "stable_sessions": 8,
        "total_sessions": 8,
        "slowdown_flagged": False,
    }
    assert scored["load_to_ready_ns"] == {
        "median_ns": "420000000",
        "minimum_ns": 420_000_000,
        "maximum_ns": 420_000_000,
        "session_count": 8,
    }
    assert scored["finish_duration_ns"] == {
        "median_ns": "15000000",
        "minimum_ns": 15_000_000,
        "maximum_ns": 15_000_000,
        "session_count": 8,
        "reference_duration_ns": 14_500_000,
        "finish_growth_ratio": "0.0015625",
    }
    assert stopped["median_step_ns"] is None
    assert stopped["spread"] is None
    assert stopped["step_counts"] is None
    assert stopped["load_to_ready_ns"] is None
    assert stopped["finish_duration_ns"] is None
    assert stopped["outcome"] == "unmeasurable_within_plan_limits"


@pytest.mark.parametrize(
    ("base_kind", "forbidden_key", "payload"),
    [
        pytest.param("scored", "steady_step_timing", {"median_ns": 500}, id="scored-steady-timing"),
        pytest.param("scored", "compile_and_warmup_ns", 7, id="scored-compile-warmup-ns"),
        pytest.param("scored", "session_load_time", 42, id="scored-session-load-time"),
        pytest.param(
            "scored", "engine_reported_timing", {"median_ns": 500}, id="scored-engine-reported"
        ),
        pytest.param("stopped", "steady_step_timing", {"median_ns": 500}, id="stopped-steady"),
        pytest.param("stopped", "compile_and_warmup_ns", 7, id="stopped-compile-warmup-ns"),
        pytest.param("stopped", "step_timing_ns", 500, id="stopped-step-timing-ns"),
    ],
)
def test_should_refuse_engine_reported_timing_when_planted_beside_valid_report(
    base_kind: str, forbidden_key: str, payload: JsonValue
) -> None:
    # Given: an otherwise valid training report with one forbidden engine-reported timing key.
    report = (
        _valid_scored_training_report()
        if base_kind == "scored"
        else _valid_stopped_training_report()
    )
    assert extract_training_step_times(report)["compile_and_warmup_separated"] is True
    tainted = {**report, forbidden_key: payload}

    # When: extracting training step times from the tainted report.
    with pytest.raises(BenchmarkError) as refusal:
        extract_training_step_times(tainted)

    # Then: extraction fails closed with BENCH_ENGINE_REPORTED_TIMING naming the planted key.
    assert refusal.value.code == "BENCH_ENGINE_REPORTED_TIMING"
    assert forbidden_key in str(refusal.value)


def _set_nested(report: JsonObject, section: str, key: str, value: JsonValue) -> None:
    target = report[section]
    assert isinstance(target, dict)
    target[key] = value


def _mutated_report(mutator: str) -> JsonObject:
    report = copy.deepcopy(_valid_scored_training_report())
    actions: dict[str, Callable[[], object]] = {
        "median-only-precision": lambda: report.__setitem__("precision", {"median": "1250000"}),
        "null-precision-max": lambda: _set_nested(report, "precision", "maximum", None),
        "missing-frozen-counts": lambda: _set_nested(report, "train_session", "frozen", None),
        "empty-frozen-counts": lambda: _set_nested(report, "train_session", "frozen", {}),
        "zero-frozen-n": lambda: _set_nested(
            report, "train_session", "frozen", {"W": 16, "R_warm": 5, "N": 0, "L": 336}
        ),
        "precision-without-estimates": lambda: report.__setitem__(
            "interval_estimates_ns_per_step", []
        ),
        "missing-timing-scope": lambda: report.pop("timing_scope"),
        "missing-speed-scope": lambda: report.pop("training_speed_scope"),
        "wrong-speed-scope": lambda: report.__setitem__("training_speed_scope", "steady_state"),
        "non-decimal-estimate": lambda: report.__setitem__(
            "interval_estimates_ns_per_step", ["NaN"]
        ),
    }
    actions[mutator]()
    return report


@pytest.mark.parametrize(
    ("mutator", "expected_code", "expected_fragment"),
    [
        pytest.param(
            "median-only-precision",
            "BENCH_SCHEMA_TYPE",
            "precision.minimum",
            id="median-only-precision",
        ),
        pytest.param(
            "null-precision-max",
            "BENCH_SCHEMA_TYPE",
            "precision.maximum",
            id="null-precision-maximum",
        ),
        pytest.param(
            "missing-frozen-counts",
            "BENCH_FAIR_COMPARISON_TIMING",
            "train_session.frozen is required",
            id="missing-frozen-counts",
        ),
        pytest.param(
            "empty-frozen-counts",
            "BENCH_SCHEMA_TYPE",
            "train_session.frozen.W",
            id="empty-frozen-counts",
        ),
        pytest.param(
            "zero-frozen-n",
            "BENCH_SCHEMA_TYPE",
            "train_session.frozen.N",
            id="zero-frozen-n",
        ),
        pytest.param(
            "precision-without-estimates",
            "BENCH_FAIR_COMPARISON_TIMING",
            "median step time cannot be reported when interval_estimates_ns_per_step is empty",
            id="precision-without-estimates",
        ),
        pytest.param(
            "missing-timing-scope",
            "BENCH_SCHEMA_TYPE",
            "timing_scope",
            id="missing-timing-scope",
        ),
        pytest.param(
            "missing-speed-scope",
            "BENCH_SCHEMA_TYPE",
            "training_speed_scope",
            id="missing-training-speed-scope",
        ),
        pytest.param(
            "wrong-speed-scope",
            "BENCH_FAIR_COMPARISON_TIMING",
            f"training_speed_scope must be {TRAIN_SPEED_SCOPE!r}",
            id="wrong-training-speed-scope",
        ),
        pytest.param(
            "non-decimal-estimate",
            "BENCH_FAIR_COMPARISON_TIMING",
            "interval_estimates_ns_per_step[0] must be decimal text",
            id="non-decimal-interval-estimate",
        ),
    ],
)
def test_should_fail_closed_when_training_timing_fields_are_missing_or_malformed(
    mutator: str, expected_code: str, expected_fragment: str
) -> None:
    # Given: a scored training report with one missing, incomplete, or malformed timing field.
    report = _mutated_report(mutator)

    # When: extracting training step times.
    with pytest.raises(BenchmarkError) as refusal:
        extract_training_step_times(report)

    # Then: extraction fails closed with exact code and offending field, never falling back.
    assert refusal.value.code == expected_code
    assert expected_fragment in str(refusal.value)
