"""Forward point reports from synthetic session records, not an observed speed claim."""

import copy
from pathlib import Path

from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.adaptive.adaptive_checkpoints import checkpoint_history_record
from kamerton_benchmark.adaptive.adaptive_history import history_record, retain_history
from kamerton_benchmark.forward_session.parameters import SESSION_BASIS, supplemental_work
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.forward_session.scaling_check import scaling_check
from kamerton_benchmark.forward_session.time_budget import (
    CORRECTNESS_TIMING_SCOPE,
    Exchange,
    SessionPlan,
    Stage,
    TimeBudget,
    scored_allowance,
)
from kamerton_benchmark.forward_session.time_budget_collection import (
    CALIBRATION_COUNTS,
    point_outcome,
)
from kamerton_benchmark.forward_session.time_budget_session import derive_session_record
from kamerton_benchmark.jsonio import (
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_parameters import (
    STATE_RECORDS_MODE,
    forward_session_parameters,
)
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.storage.artifacts import file_record
from kamerton_benchmark.storage.store import FileStore
from ordinary_session_test_support import SOURCE_BINDING

from ..support import synthetic_forward_raw, time_budget_parameters

_MEASURED_WORK = 1000
_INTERVAL_NS = 1_000_000_000
# One interval 13.9% slower than the other eight: range over median 0.139, above the 0.10 rule.
SPREAD_INTERVAL_NS = 1_139_000_000
_PREPARATION: JsonObject = {"duration_ns": 2_000_000_000}
_LAST_START = 2


def _session(
    stage: str,
    ordinal: int,
    *,
    intervals_ns: list[int] | None = None,
    timed: bool = True,
    warm_end: str | None = None,
) -> JsonObject:
    durations = (
        list(intervals_ns)
        if intervals_ns is not None
        else ([_INTERVAL_NS, _INTERVAL_NS, _INTERVAL_NS] if stage == "score" and timed else [])
    )
    resolved_warm_end = (
        warm_end if warm_end is not None else ("stable" if timed else "work_allowance")
    )
    stop = "policy_complete" if timed else "scored_run_budget_seconds"
    record: JsonObject = {
        "stage": stage,
        "completed_total_work": 100 * 7 + _MEASURED_WORK * len(durations),
        "warm_round_work_count": 100,
        "warm_rounds_ns": [300_000_000] * 7,
        "calibrated_work_count": _MEASURED_WORK if stage == "calibration" else None,
        "fastest_round_ns": 100_000_000,
        "warm_end": resolved_warm_end,
        "warm_stable": resolved_warm_end == "stable",
        "warm_slowdown": {"flagged": stage == "score" and ordinal == 0},
        "time_to_full_speed_ns": 2_500_000_000 if timed else None,
        "measured_work_count": _MEASURED_WORK if stage == "score" and durations else None,
        "measured_duration_ns": durations[0] if stage == "score" and durations else None,
        "measured_intervals_ns": list[JsonValue](durations),
        "measured_interval_count": len(durations),
        "over_time_budget": None if timed else "scored_run_budget_seconds",
        "stop": stop,
        "runs": [
            {"phase": "calibration", "work_count": 500, "duration_ns": 500_000_000},
            {"phase": "calibration", "work_count": 1000, "duration_ns": 1_000_000_000},
        ]
        if stage == "calibration"
        else [],
    }
    return {
        "position": {"stage": stage, "ordinal": ordinal},
        "counts": CALIBRATION_COUNTS,
        "sample": {
            "sample_id": f"sample-{stage}-{ordinal}",
            "request_id": f"request-{stage}-{ordinal}",
            "stage": stage,
            "ordinal": ordinal,
            "load_to_ready": {"duration_ns": 1_500_000_000},
            "duration_ns": record["measured_duration_ns"],
            "session_time_budget": record,
            "preparation_to_ready": _PREPARATION,
            "environment_diagnostics": {
                "poll_count": 2,
                "mains_online_throughout": True,
                "profile_values": ["performance"],
                "profile_assessable": True,
            },
        },
        "before": healthy_boundary(),
        "after": healthy_boundary(),
    }


def _raw(
    *,
    untimed_start: bool = False,
    first_interval_ns: int = _INTERVAL_NS,
    warm_unsettled: bool = False,
) -> JsonObject:
    intervals: list[JsonValue] = []
    for ordinal in range(3):
        if untimed_start and ordinal == _LAST_START:
            intervals.append(_session("score", ordinal, timed=False, intervals_ns=[]))
        elif ordinal == 0:
            intervals.append(
                _session(
                    "score",
                    ordinal,
                    intervals_ns=[first_interval_ns, _INTERVAL_NS, _INTERVAL_NS],
                    warm_end="not_stable_at_maximum" if warm_unsettled else "stable",
                )
            )
        else:
            intervals.append(_session("score", ordinal))
    metadata: JsonObject = {
        "policy": "session_time_budget",
        "limit_reason": "scored_run_budget_seconds" if untimed_start else None,
        "calibration_counts": CALIBRATION_COUNTS,
        "calibration": _session("calibration", 0),
        "frozen": {"calibration_warm_end": "stable", "counts": CALIBRATION_COUNTS},
        "intervals": intervals,
    }
    metadata["outcome"] = point_outcome(metadata, 9)
    parameters = time_budget_parameters()
    require_object(parameters["fitness"], "fitness")["power_profile"] = "performance"
    return synthetic_forward_raw(metadata, parameters, SOURCE_BINDING)


def test_should_show_diagnostic_speed_when_every_session_warmed_and_timed() -> None:
    # Given: A calibration and 3 stable starts delivering 9 intervals total.
    raw = _raw()
    # When: The report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: The speed is observed with median and range, plus per-start summary and telemetry.
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1000000",
    }
    assert "procedure_status" not in report
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    assert report["baseline_usage"] == ("diagnostic_only_no_accepted_route_baseline")
    assert report["warm_slowdown_sessions"] != [] and report["fix_list_flag"] is True
    assert "start_schedule_summary" in report
    assert "interval_telemetry" in report
    loads = require_array(report["load_to_ready"], "load to READY")
    assert len(loads) == 1 + 3
    assert {require_object(value, "load")["status"] for value in loads} == {"observed"}


def test_should_publish_partial_estimate_when_a_limit_stopped_the_last_start() -> None:
    # Given: Two completed 3-interval starts (6 intervals) and one start stopped before measurement.
    raw = _raw(untimed_start=True)
    original = copy.deepcopy(raw)
    # When: The report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: Partial estimate is observed with median+range, no steadiness verdict, all starts kept.
    partial_count = 6
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1000000",
    }
    assert report["precision"] is None
    assert (
        len(require_array(report["interval_estimates_ns_per_forward"], "estimates"))
        == partial_count
    )
    assert "scored_outside_plan_limits" in str(report["reason"])
    assert "measured_intervals_6_of_9" in str(report["reason"])
    metadata = require_object(original["forward_session"], "metadata")
    assert report["scored_observations"] == metadata["intervals"]


def test_should_keep_the_median_and_range_unqualified_when_the_spread_exceeds_the_rule() -> None:
    # Given: 9 intervals whose positive estimates spread 0.139 of their median (rule 0.10).
    raw = _raw(first_interval_ns=SPREAD_INTERVAL_NS)
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: median and range stay, unqualified, naming the spread rule and ratio.
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1139000",
    }
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    assert str(report["reason"]).split("; ") == [
        "inference_numerics_not_verified",
        "precision_not_satisfied",
        "range_over_median_0.139_above_maximum_ratio_0.10",
    ]
    precision = require_object(report["precision"], "precision")
    assert precision["satisfies_precision_rule"] is False
    assert precision["range_over_median"] == "0.139"


def test_should_omit_steadiness_verdict_when_a_partial_set_has_wide_spread() -> None:
    # Given: a partial 6-of-9 set with wide spread stopped by scored_run_budget_seconds.
    raw = _raw(untimed_start=True, first_interval_ns=SPREAD_INTERVAL_NS)
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: partial median and range are still published, with no steadiness verdict.
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "1000000",
        "minimum_ns": "1000000",
        "maximum_ns": "1139000",
    }
    assert report["precision"] is None
    assert "measured_intervals_6_of_9" in str(report["reason"])
    assert "range_over_median" not in str(report["reason"])


def test_should_publish_unqualified_time_when_warmup_did_not_settle() -> None:
    # Given: 9 timed intervals where one start did not settle during warm-up.
    raw = _raw(warm_unsettled=True)
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: time and range stay published with explicit warmup_unsettled reason.
    assert require_object(report["inference_speed"], "inference_speed")["status"] == "observed"
    assert "warmup_unsettled" in str(report["reason"])
    assert "scored_unqualified" in str(report["reason"])


def test_should_add_no_precision_reason_when_the_spread_is_within_the_rule() -> None:
    # Given: 9 equal timed intervals across 3 starts.
    raw = _raw()
    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: the speed is observed and the reason names only the unverified numerics.
    assert require_object(report["precision"], "precision")["satisfies_precision_rule"] is True
    assert report["reason"] == "inference_numerics_not_verified"


def _session_observation(
    original: JsonObject, declared: JsonObject, stage: Stage, ordinal: int, mode: str
) -> JsonObject:
    """Keep existing receipt fields and derive the complete time-budget record through its owner."""
    budget = TimeBudget.from_parameters(declared)
    cycle = int(str(declared["inference_cycle_length"]))
    intervals_in_start = budget.interval_schedule[ordinal] if stage == "score" else 1
    allowance = scored_allowance(
        (128, 1024, cycle), 100_000_000, budget, measured_intervals=intervals_in_start
    )
    counts: JsonObject = (
        copy.deepcopy(CALIBRATION_COUNTS)
        if stage == "calibration"
        else {
            "session_work_limit": max(cycle, 2)
            if stage == "correctness"
            else allowance["session_work_limit"],
            "warm_round_work_count": None if stage == "correctness" else 128,
            "measured_work_count": None if stage == "correctness" else 1024,
            **({"measured_interval_count": intervals_in_start} if stage == "score" else {}),
        }
    )
    plan = SessionPlan(
        stage,
        budget,
        128 if stage == "score" else None,
        1024 if stage == "score" else None,
        measured_intervals=intervals_in_start,
    )
    history = [Exchange("warm", 128, 300_000_000)] * 7
    stop, forced = "policy_complete", False
    if stage == "calibration":
        history = [
            Exchange("ramp", 128, 100_000_000),
            *history,
            Exchange("calibration", 512, 500_000_000),
            Exchange("calibration", 1024, 1_000_000_000),
        ]
    elif stage == "correctness":
        history = [Exchange("correctness", 1, 10)]
    elif mode == "limited" and ordinal == _LAST_START:
        stop = "scored_run_budget_seconds"
    else:
        if mode == "unqualified" and ordinal == 0:
            history, forced = history[:2], True
        history.extend(Exchange("measured", 1024, 1_000_000_000) for _ in range(intervals_in_start))
    record = derive_session_record(
        plan, history, (stop, forced, None), (int(str(counts["session_work_limit"])), 100)
    )
    observation = copy.deepcopy(original)
    sample = require_object(observation["sample"], "sample")
    sample.pop("session_stability", None)
    sample.pop("engine_thread_use", None)
    context: JsonObject = {
        "kind": SESSION_BASIS,
        "policy": "session_time_budget",
        "stage": stage,
        "ordinal": ordinal,
        "source": require_object(sample["session_context"], "context")["source"],
        **counts,
        "point_started_ns": 1,
        "prior_scored_run_ns": 0,
        "evidence_reserve": {"file_count": 0, "byte_count": 0},
    }
    position: JsonObject = {
        "stage": stage,
        "ordinal": ordinal,
    }
    sample.update(
        **position,
        step_count=counts["session_work_limit"],
        session_context=context,
        session_time_budget=record,
        duration_ns=record["measured_duration_ns"],
        timing_scope=CORRECTNESS_TIMING_SCOPE if stage == "correctness" else SESSION_TIMING_SCOPE,
    )
    observation.update(position=position, counts=counts)
    return observation


def _selected_session_parameters(bundle: Path, raw: JsonObject) -> JsonObject:
    """Bind the synthetic report fixture to the bundle's synthetic multi-start MEAS-001 policy."""
    base_params = require_object(raw["measurement_parameters"], "parameters")
    meas_doc = load_json(bundle.parents[5] / "spec/decisions/MEAS-001.json", "bundle MEAS-001")
    policy = require_object(meas_doc["normative_value"], "MEAS-001 normative_value")
    declared = forward_session_parameters(
        policy,
        inference_cycle_length=base_params["inference_cycle_length"],
        change={"kind": "plan", "description": "Selected policy over synthetic report receipts."},
    )
    require_object(declared["fitness"], "fitness")["power_profile"] = "performance"
    declared["lock_identity"] = base_params["lock_identity"]
    declared["state_retention"] = STATE_RECORDS_MODE
    return declared


def _session_raw(bundle: Path, mode: str) -> JsonObject:
    """Project a standalone time-budget raw record directly from a measured forward bundle."""
    raw = copy.deepcopy(load_json(bundle / "raw.json", "raw"))
    digests = copy.deepcopy(require_object(raw["decision_digests"], "decision digests"))
    declared = _selected_session_parameters(bundle, raw)
    previous = require_object(raw["forward_session"], "session")
    intervals = require_array(previous["intervals"], "intervals")
    original = require_object(previous["calibration"], "calibration")
    calibration = _session_observation(original, declared, "calibration", 0, mode)
    counts = _session_observation(original, declared, "score", 0, mode)["counts"]
    cycle = int(str(declared["inference_cycle_length"]))
    shared = {
        name: copy.deepcopy(previous[name])
        for name in (
            "scope_sha256",
            "change_identities",
            "machine_setup",
            "initial_boundary",
            "attempt_id",
            "queue_revision",
            "history_head",
            "history_store_root",
            "started_ns",
            "completed_ns",
            "comparison",
        )
    }
    metadata: JsonObject = {
        **shared,
        "policy": "session_time_budget",
        "limit_reason": "scored_run_budget_seconds" if mode == "limited" else None,
        "prior_measurements": [],
        "calibration_counts": copy.deepcopy(CALIBRATION_COUNTS),
        "calibration": calibration,
        "frozen": {
            "counts": counts,
            "fastest_round_ns": 100_000_000,
            "allowance": scored_allowance(
                (128, 1024, cycle), 100_000_000, TimeBudget.from_parameters(declared)
            ),
            "calibration_warm_end": "stable",
        },
        "intervals": [
            _session_observation(
                require_object(value, "interval"), declared, "score", ordinal, mode
            )
            for ordinal, value in enumerate(intervals[:3])
        ],
        "scored_set_started": True,
    }
    if mode == "calibration_limit":
        metadata.update(
            calibration=None,
            frozen=None,
            intervals=[],
            scored_set_started=False,
            limit_reason="retained_evidence",
        )
    metadata["outcome"] = point_outcome(metadata, 9)
    metadata["scaling_check"] = scaling_check(metadata, declared)
    raw.update(
        measurement_parameters=declared,
        decision_digests=digests,
        timing_scope=SESSION_TIMING_SCOPE,
        forward_session=metadata,
        pairs=[],
        warmup=[],
        correctness_samples=[],
        ipc_diagnostics=[],
    )
    if "memory_run" in raw:
        require_object(raw["memory_run"], "memory run")["step_count"] = supplemental_work(
            declared, raw
        )
    _apply_session_report_kind(raw, declared, intervals[:2], mode)
    return raw


def _apply_session_report_kind(
    raw: JsonObject, declared: JsonObject, samples_source: list[JsonValue], mode: str
) -> None:
    """Retain correctness and build projections distinct from scored benchmark reports."""
    if mode == "correctness":
        declared.pop("state_retention", None)
        raw.pop("memory_run", None)
        raw.update(
            report_kind="correctness",
            timing_scope="not_measured",
            forward_session={
                "policy": "session_time_budget",
                "outcome": "correctness",
                "work_count": 1,
            },
            correctness_samples=[
                _session_observation(
                    require_object(value, "interval"), declared, "correctness", ordinal, mode
                )["sample"]
                for ordinal, value in enumerate(samples_source)
            ],
        )
    elif mode == "build":
        declared.pop("state_retention", None)
        raw["report_kind"] = "build"
        raw["timing_scope"] = "not_measured"
        for field in (
            "forward_session",
            "memory_run",
            "session_start",
            "warmup_stability_observed",
            "resident_forward_sequence",
        ):
            raw.pop(field, None)


def _add_session_history(raw: JsonObject, report: JsonObject, store: FileStore) -> None:
    """Retain completed and failed history through their existing real projection owners."""
    metadata = require_object(raw["forward_session"], "metadata")
    reference = file_record(store.root, store.root / "report.json")
    completed = history_record(raw, report, reference)
    completed.update(
        raw_reference=file_record(store.root, store.root / "raw.json"),
        source_bundle="TEST_ONLY",
        store_root=str(store.root),
    )
    marker: JsonObject = {**completed, "counts": CALIBRATION_COUNTS}
    failed = checkpoint_history_record(marker, reference)
    failed.update(
        checkpoint_references=[reference], source_bundle="TEST_ONLY", store_root=str(store.root)
    )
    history: list[JsonValue] = [completed, failed]
    retain_history(history)
    metadata["prior_measurements"] = history
