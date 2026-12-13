"""Controls for 3x3 multi-interval train replay parity and equal-step repeatability."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import jsonschema
import pytest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS
from kamerton_benchmark.forward_session.time_budget import (
    TIME_BUDGET_POLICY,
    TimeBudget,
    scored_forward_start_counts,
)
from kamerton_benchmark.forward_session.time_budget_replay import _require_context
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from kamerton_benchmark.train_session.policy import assess_train_repeatability, train_point_outcome
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report

from train_session.test_train_session_end_to_end import (
    _fast_train_parameters,
    _run_collector_point,
)
from train_session.test_train_session_report import (
    _synthetic_interval,
    _synthetic_raw_point,
)

_REPO_ROOT = Path(__file__).resolve().parents[4]
_STANDARD_STARTS = 3
_STANDARD_INTERVALS = 9
_TWO_GROUPS = 2
_THREE_GROUPS = 3
_REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"


def _assert_3x3_tamperings_refused(bundle: Path, raw: JsonObject) -> None:
    # Control 1: altering a start's declared interval count / work limit is refused.
    altered_count = deepcopy(raw)
    altered_intervals = require_array(
        require_object(altered_count["train_session"], "ts")["intervals"], "intervals"
    )
    start_two = require_object(altered_intervals[2], "start 2")
    require_object(start_two["counts"], "counts")["measured_interval_count"] = 2
    with pytest.raises(BenchmarkError) as count_err:
        verify_train_session_metadata(bundle, altered_count)
    assert count_err.value.code == "BENCH_SESSION_REPLAY"

    # Control 2: stripping measured_interval_count from a start is refused.
    stripped = deepcopy(raw)
    stripped_intervals = require_array(
        require_object(stripped["train_session"], "ts")["intervals"], "intervals"
    )
    require_object(require_object(stripped_intervals[0], "start 0")["counts"], "counts").pop(
        "measured_interval_count"
    )
    with pytest.raises(BenchmarkError) as strip_err:
        verify_train_session_metadata(bundle, stripped)
    assert strip_err.value.code == "BENCH_SCHEMA_FIELDS"

    # Control 2b: stripping measured_interval_count from BOTH counts and context is also refused.
    stripped_both = deepcopy(stripped)
    sb_intervals = require_array(
        require_object(stripped_both["train_session"], "ts")["intervals"], "intervals"
    )
    require_object(
        require_object(require_object(sb_intervals[0], "start 0")["sample"], "s")[
            "session_context"
        ],
        "ctx",
    ).pop("measured_interval_count")
    with pytest.raises(BenchmarkError) as strip_both_err:
        verify_train_session_metadata(bundle, stripped_both)
    assert strip_both_err.value.code == "BENCH_SESSION_REPLAY"

    # Control 3: altering start order (raw swap of starts 0 and 2) is refused.
    swapped = deepcopy(raw)
    swapped_intervals = require_array(
        require_object(swapped["train_session"], "ts")["intervals"], "intervals"
    )
    swapped_intervals[0], swapped_intervals[2] = swapped_intervals[2], swapped_intervals[0]
    with pytest.raises(BenchmarkError) as swap_err:
        verify_train_session_metadata(bundle, swapped)
    assert swap_err.value.code == "BENCH_SESSION_REPLAY"

    # Control 4: tampering prior_scored_run_ns on start 1 is refused by replay.
    bad_prior = deepcopy(raw)
    bp_intervals = require_array(
        require_object(bad_prior["train_session"], "ts")["intervals"], "intervals"
    )
    require_object(
        require_object(require_object(bp_intervals[1], "start 1")["sample"], "s")[
            "session_context"
        ],
        "ctx",
    )["prior_scored_run_ns"] = 1
    with pytest.raises(BenchmarkError) as prior_err:
        verify_train_session_metadata(bundle, bad_prior)
    assert prior_err.value.code == "BENCH_SESSION_REPLAY"


def test_should_collect_and_replay_3x3_train_bundle_when_weights_change_and_refuse_tampering(
    tmp_path: Path,
) -> None:
    # Given: A live supervised deterministic changing-weight cyclic engine under 3x3 schedule.
    params = _fast_train_parameters()

    # When: Collecting a complete 3x3 training point and replaying it through the real verifier.
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=0.002, parameters=params)
    metadata = require_object(raw["train_session"], "train_session")
    intervals = require_array(metadata["intervals"], "intervals")
    records = [
        require_object(
            require_object(require_object(item, "iv")["sample"], "s")["session_time_budget"],
            "rec",
        )
        for item in intervals
    ]
    rep_obs = require_object(metadata["repeatability_observation"], "repeatability_observation")

    # Then: 3 starts deliver (3, 3, 3) = 9 intervals and all three match at equal step counts.
    assert len(intervals) == _STANDARD_STARTS
    assert [rec["measured_interval_count"] for rec in records] == [3, 3, 3]
    assert records[0]["completed_total_work"] == records[1]["completed_total_work"]
    assert records[1]["completed_total_work"] == records[2]["completed_total_work"]
    assert records[0]["final_state_digest"] == records[1]["final_state_digest"]
    assert records[1]["final_state_digest"] == records[2]["final_state_digest"]
    assert rep_obs["declared_repeatable"] is True
    assert rep_obs["digest_scope"] == "final_state"
    assert rep_obs["comparison_status"] == "matched"
    assert rep_obs["comparable_start_count"] == _STANDARD_STARTS
    assert rep_obs["all_match"] is True
    assert rep_obs["mismatch_observed"] is False
    finish_check = require_object(metadata["finish_growth_check"], "finish_growth_check")
    assert finish_check["status"] in {"observed", "not_applicable_single_step"}
    assert "growth_flagged" not in finish_check
    assert metadata["outcome"] in {"scored", "scored_unqualified"}

    # And: Real hardware-free replay verifier PASSES cleanly on the collected 3x3 bundle.
    verify_train_session_metadata(bundle, raw)

    # And: Repeatability observation conforms to the closed JSON Schema.
    schema = json.loads(
        (_REPO_ROOT / "benchmarks/schemas/command-envelope.schema.json").read_text(encoding="utf-8")
    )
    jsonschema.validate(
        rep_obs,
        {"$defs": schema["$defs"], "$ref": "#/$defs/trainSessionRepeatabilityObservation"},
    )

    # And: Altering a start count, stripping measured_interval_count, reordering, or prior ns fail.
    _assert_3x3_tamperings_refused(bundle, raw)


def _record_with_steps(completed_total_work: int, digest: str) -> JsonObject:
    return {
        "completed_total_work": completed_total_work,
        "final_state_digest": digest,
        "measured_work_count": 1,
        "measured_duration_ns": 10_000_000_000,
        "measured_intervals_ns": [10_000_000_000, 10_000_000_000, 10_000_000_000],
        "measured_interval_count": 3,
        "finish_duration_ns": 10_000_000,
        "warm_stable": True,
        "over_time_budget": None,
    }


def _report_with_repeatability(repeatability: JsonObject, outcome: str) -> JsonObject:
    cal = _synthetic_interval("calibration", 0, 10_000_000_000, 1)
    intervals: list[JsonValue] = [
        _synthetic_interval("score", ordinal, 10_000_000_000, 1)
        for ordinal in range(_STANDARD_STARTS)
    ]
    raw = _synthetic_raw_point(cal, intervals, {"W": 1, "R_warm": 6, "N": 1, "L": 9})
    ts_meta = require_object(raw["train_session"], "train_session")
    ts_meta["repeatability_observation"] = repeatability
    ts_meta["outcome"] = outcome
    return derive_train_session_report(raw, _REPORT_SCHEMA, IDENTITY_FIELDS)


def test_should_detect_mismatch_and_mark_not_assessed_when_step_groups_vary() -> None:
    # Given: (a) Planted mismatch at equal steps (10 vs 10) plus an 8-step start, and
    # (b) all-distinct step counts (10, 8, 6) with zero equal-step start pairs.
    digest_a = "a" * 64
    digest_b = "b" * 64
    digest_c = "c" * 64
    planted_mismatch_records = [
        _record_with_steps(10, digest_a),
        _record_with_steps(10, digest_b),
        _record_with_steps(8, digest_c),
    ]
    no_equal_steps_records = [
        _record_with_steps(10, digest_a),
        _record_with_steps(8, digest_b),
        _record_with_steps(6, digest_c),
    ]

    # When: Assessing repeatability across valid equal-step, mismatch, and <2 comparable starts.
    equal_steps_ok = assess_train_repeatability(
        [
            _record_with_steps(10, digest_a),
            _record_with_steps(10, digest_a),
            _record_with_steps(8, digest_c),
        ],
        declared_repeatable=True,
    )
    mismatch_obs = assess_train_repeatability(planted_mismatch_records, declared_repeatable=True)
    unassessed_obs = assess_train_repeatability(no_equal_steps_records, declared_repeatable=True)
    unassessed_nonrep = assess_train_repeatability(
        no_equal_steps_records, declared_repeatable=False
    )

    # Then: Equal-step changing-weight passes, mismatch is caught, and <2 starts is not_assessed.
    assert equal_steps_ok["comparison_status"] == "matched"
    assert equal_steps_ok["comparable_start_count"] == _TWO_GROUPS
    assert equal_steps_ok["all_match"] is True and equal_steps_ok["mismatch_observed"] is False
    assert mismatch_obs["comparison_status"] == "mismatch"
    assert mismatch_obs["mismatch_observed"] is True
    assert mismatch_obs["all_match"] is False

    assert unassessed_obs["comparison_status"] == "not_assessed"
    assert unassessed_obs["comparable_start_count"] == 0
    assert unassessed_obs["all_match"] is None
    assert unassessed_obs["mismatch_observed"] is False
    groups = require_array(unassessed_obs["step_groups"], "step_groups")
    assert len(groups) == _THREE_GROUPS
    assert all(
        require_object(group, "g")["comparable"] is False
        and require_object(group, "g")["all_match"] is None
        for group in groups
    )

    cal_sample: JsonObject = {
        "sample": {"session_time_budget": {"warm_end": "stable", "over_time_budget": None}}
    }
    scored_meta: JsonObject = {
        "frozen": {"W": 1, "R_warm": 6, "N": 1, "L": 9},
        "limit_reason": None,
        "calibration": cal_sample,
        "intervals": cast(
            list[JsonValue],
            [
                {"sample": {"session_time_budget": _record_with_steps(10, digest_a)}}
                for _ in range(_STANDARD_STARTS)
            ],
        ),
    }
    finish_ok: JsonObject = {"status": "not_applicable_single_step"}
    assert train_point_outcome(scored_meta, finish_ok, equal_steps_ok, _STANDARD_INTERVALS) == (
        "scored"
    )
    assert (
        train_point_outcome(scored_meta, finish_ok, mismatch_obs, _STANDARD_INTERVALS)
        == "scored_unqualified"
    )
    assert train_point_outcome(scored_meta, finish_ok, unassessed_obs, _STANDARD_INTERVALS) == (
        "scored"
    )
    assert train_point_outcome(scored_meta, finish_ok, unassessed_nonrep, _STANDARD_INTERVALS) == (
        "scored"
    )

    mismatch_report = _report_with_repeatability(mismatch_obs, "scored_unqualified")
    assert "declared_repeatability_mismatch" in str(mismatch_report["reason"])
    assert mismatch_report["qualification"] == "unqualified"


def test_should_match_forward_3x3_counts_when_verifying_replay_context() -> None:
    # Given: Standard 3x3 forward session parameters and frozen calibration counts.
    fwd_params = deepcopy(time_budget_parameters())
    fwd_budget = TimeBudget.from_parameters(fwd_params)
    frozen_fwd: JsonObject = {
        "counts": {
            "session_work_limit": 40,
            "warm_round_work_count": 2,
            "measured_work_count": 10,
        },
        "fastest_round_ns": 1_000_000_000,
    }
    # When: Deriving per-start counts for start 0 and start 2 (3 intervals each).
    start_zero = scored_forward_start_counts(frozen_fwd, fwd_budget, 1, 0)
    altered_counts = {**start_zero, "measured_interval_count": 2}
    fake_raw: JsonObject = {
        "forward_session": {},
        "binding": {
            "source_commit": None,
            "source_tree": "17" * 20,
            "source_object_format": "sha1",
            "source_input_paths": ["x"],
            "spec_versions": {},
            "file_format_versions": {},
            "protocol_versions": {},
        },
    }
    context_zero: JsonObject = {
        "kind": SESSION_BASIS,
        "policy": TIME_BUDGET_POLICY,
        "stage": "score",
        "ordinal": 0,
        "source": fake_raw["binding"],
        "point_started_ns": 10,
        "prior_scored_run_ns": 0,
        "evidence_reserve": {"file_count": 1, "byte_count": 1},
        **start_zero,
    }
    # Then: Exact schedule counts and prior_scored_run_ns pass; altered values fail closed.
    assert start_zero["measured_interval_count"] == _STANDARD_STARTS
    _require_context(context_zero, fake_raw, ("score", 0), start_zero, prior_scored_run_ns=0)
    with pytest.raises(BenchmarkError) as mismatch_err:
        _require_context(
            context_zero, fake_raw, ("score", 0), altered_counts, prior_scored_run_ns=0
        )
    assert mismatch_err.value.code == "BENCH_SESSION_REPLAY"
    with pytest.raises(BenchmarkError) as prior_err:
        _require_context(context_zero, fake_raw, ("score", 0), start_zero, prior_scored_run_ns=5)
    assert prior_err.value.code == "BENCH_SESSION_REPLAY"
