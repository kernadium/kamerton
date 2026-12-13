"""Unit and refusal tests for train_session parameters and policy."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement.measurement_admission import route_repeatability_declared
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.models import BenchmarkCell, BenchmarkPlan
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.worker import WorkerClient
from kamerton_benchmark.train_session.collection import TrainSessionCollector
from kamerton_benchmark.train_session.parameters import (
    TRAIN_SESSION_BASIS,
    TrainTimeBudget,
    scored_work_limit,
    validate_train_session_parameters,
)
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionLimits,
    TrainSessionPlan,
    assess_train_repeatability,
    check_finish_growth,
    freeze_calibration,
    train_point_outcome,
    train_policy_step,
    train_session_overrun,
    warm_slowdown,
)
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)
from meas_policy_test_support import STANDARD_SAMPLING, STANDARD_TRAIN_TIME_BUDGET
from ordinary_session_test_support import SOURCE_BINDING

_STANDARD_INTERVALS = 9
_STANDARD_STARTS = 3
_TEST_TRAIN_TIME_BUDGET: JsonObject = dict(STANDARD_TRAIN_TIME_BUDGET)
_SHA = "a" * 64
_SHA_ALT = "b" * 64
_CALIBRATED_W = 4
_CALIBRATED_R_WARM = 6
_CALIBRATED_N = 16
_SLOW_COMPLETED_COUNT = 2
_EXPECTED_NORMAL_LIMIT = 28
_EXPECTED_CYCLE_FLOOR = 8
_EXPECTED_SAFETY_BOUND = 2_147_483_647
_MISMATCH_INDEX = 2


def valid_train_parameters(*, cycle_length: int = 8) -> JsonObject:
    """Return closed-schema valid ordinary_train_session_completed_work_v1 parameters."""
    return {
        "measurement_basis": TRAIN_SESSION_BASIS,
        "state_retention": "records_only_diagnostic_v1",
        "train_cycle_length": cycle_length,
        "sampling": dict(STANDARD_SAMPLING),
        "session_time_budget": {**_TEST_TRAIN_TIME_BUDGET, "change": None},
        "precision": {
            "metric": "observed_range_over_median",
            "maximum_ratio": "0.10",
            "positive_estimates_required": True,
        },
        "fitness": {
            "gpu_busy_percent_max": "5",
            "load_average_1m_max": "1.5",
            "competing_accelerator_processes_max": "0",
            "mains_required": True,
            "power_profile": "performance",
        },
        "lock_identity": "/synthetic/shared.lock",
    }


def _budget(cycle_length: int = 8) -> TrainTimeBudget:
    return TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=cycle_length))


def test_should_validate_parameters_and_limit_when_train_session_bounds_are_checked() -> None:
    # Given: valid ordinary_train_session_completed_work_v1 measurement parameters
    params = valid_train_parameters(cycle_length=8)
    validate_train_session_parameters(params)

    # When: computing L = max(K, min(2^31-1, R_warm*W + N))
    assert scored_work_limit(4, 3, 16, 8) == _EXPECTED_NORMAL_LIMIT
    assert scored_work_limit(1, 1, 1, 8) == _EXPECTED_CYCLE_FLOOR
    assert scored_work_limit(1_000_000, 3000, 1_000_000, 8) == _EXPECTED_SAFETY_BOUND

    # Then: unsupported fields, wrong retention, or invalid bounds refuse fail-closed
    for mutate, expected_code in (
        (lambda doc: doc.__setitem__("unknown_counts", {"count": 1}), "BENCH_SESSION_POLICY"),
        (
            lambda doc: doc.__setitem__("state_retention", "retain_raw_states"),
            "BENCH_SESSION_POLICY",
        ),
        (lambda doc: doc.__setitem__("train_cycle_length", 0), "BENCH_SCHEMA_TYPE"),
        (
            lambda doc: require_object(doc["session_time_budget"], "budget").__setitem__(
                "slowdown_ratio_max", "0.95"
            ),
            "BENCH_SESSION_POLICY",
        ),
        (
            lambda doc: require_object(doc["session_time_budget"], "budget").__setitem__(
                "session_seconds", 300
            ),
            "BENCH_SCHEMA_FIELDS",
        ),
        (
            lambda doc: require_object(doc["session_time_budget"], "budget").pop(
                "scored_run_budget_seconds"
            ),
            "BENCH_SCHEMA_FIELDS",
        ),
        (
            lambda doc: require_object(doc["session_time_budget"], "budget").__setitem__(
                "train_input_byte_limit", 0
            ),
            "BENCH_SCHEMA_TYPE",
        ),
        (
            lambda doc: require_object(doc["session_time_budget"], "budget").__setitem__(
                "train_input_file_limit", 1
            ),
            "BENCH_SCHEMA_TYPE",
        ),
        (
            lambda doc: require_object(doc["precision"], "precision").__setitem__(
                "maximum_ratio", "0.25"
            ),
            "BENCH_SESSION_POLICY",
        ),
        (
            lambda doc: require_object(doc["precision"], "precision").__setitem__(
                "positive_estimates_required", False
            ),
            "BENCH_SESSION_POLICY",
        ),
    ):
        broken = deepcopy(params)
        mutate(broken)
        with pytest.raises(BenchmarkError) as caught:
            validate_train_session_parameters(broken)
        assert caught.value.code == expected_code


def test_should_calibrate_freeze_and_flag_slowdown_when_session_trajectory_runs() -> None:
    # Given: a calibration session ramping to W=4, stabilizing at R_warm=6, calibrating N=16
    budget = _budget(cycle_length=8)
    plan = TrainSessionPlan("calibration", budget)
    history = [
        TrainExchange("ramp", 1, 200_000_000),
        TrainExchange("ramp", 2, 400_000_000),
        TrainExchange("ramp", 4, 600_000_000),
        TrainExchange("warm", 4, 595_000_000),
        TrainExchange("warm", 4, 590_000_000),
        TrainExchange("warm", 4, 585_000_000),
        TrainExchange("warm", 4, 580_000_000),
        TrainExchange("warm", 4, 580_000_000),
        TrainExchange("calibration", 4, 580_000_000),
        TrainExchange("calibration", 8, 5_500_000_000),
        TrainExchange("calibration", 16, 11_000_000_000),
    ]

    # When: deriving calibration, freezing counts, stepping a scored plan, and checking slowdown
    assert plan.next_run(history) is None
    record = derive_train_session_record(
        plan,
        history,
        TrainSessionOutcome(
            "policy_complete", None, _EXPECTED_SAFETY_BOUND, 500_000_000, 12_000_000, _SHA
        ),
    )
    frozen = freeze_calibration(record, budget.cycle_length)
    scored_plan = TrainSessionPlan(
        "score", budget, _CALIBRATED_W, _CALIBRATED_R_WARM, _CALIBRATED_N
    )
    scored_history: list[TrainExchange] = []
    for _ in range(_CALIBRATED_R_WARM):
        assert scored_plan.next_run(scored_history) == ("warm", _CALIBRATED_W)
        scored_history.append(TrainExchange("warm", _CALIBRATED_W, 500_000_000))
    next_measured = scored_plan.next_run(scored_history)
    scored_history.append(TrainExchange("measured", _CALIBRATED_N, 10_000_000_000))
    slow = warm_slowdown([400_000_000, 500_000_000, 505_000_000, 510_000_000], budget)

    # Then: frozen counts match calibration, scored plan completes, and slowdown is flagged
    assert frozen == {
        "W": _CALIBRATED_W,
        "R_warm": _CALIBRATED_R_WARM,
        "N": _CALIBRATED_N,
        "L": _CALIBRATED_R_WARM * _CALIBRATED_W + _CALIBRATED_N,
    }
    assert next_measured == ("measured", _CALIBRATED_N)
    assert scored_plan.next_run(scored_history) is None
    assert slow is not None and slow["flagged"] is True


def test_should_charge_budget_only_to_scored_measured_runs_when_checking_limits() -> None:
    # Given: a scored plan with 850s already spent in prior scored intervals (cap is 900s)
    budget = _budget()
    plan = TrainSessionPlan("score", budget, 4, 3, 16, measured_intervals=3)
    limits = TrainSessionLimits(allowance=100, prior_scored_run_ns=850_000_000_000)

    # When: running warm rounds (even very long ones) followed by scored measured intervals
    warm_history = [TrainExchange("warm", 4, 200_000_000_000) for _ in range(3)]
    assert train_policy_step(plan, [], limits) == ("warm", 4)
    assert train_policy_step(plan, warm_history, limits) == ("measured", 16)
    after_one = [*warm_history, TrainExchange("measured", 16, 60_000_000_000)]

    # Then: warm time never spends the cap, and crossing 900s in scored RUNs stops cleanly
    assert train_policy_step(plan, after_one, limits) == "scored_run_budget_seconds"
    assert train_session_overrun("scored_run_budget_seconds") == "scored_run_budget_seconds"
    assert train_session_overrun("policy_complete") is None


def test_should_retain_slow_single_step_estimates_when_exceeding_scored_run_budget() -> None:
    # Given: a slow W=1, N=1 engine whose single step takes 350s (2 rounds cross 600s warm cap)
    budget = _budget(cycle_length=4)
    cal_plan = TrainSessionPlan("calibration", budget)
    cal_history = [
        TrainExchange("ramp", 1, 350_000_000_000),
        TrainExchange("warm", 1, 350_000_000_000),
    ]
    assert cal_plan.next_run(cal_history) is None
    cal_record = derive_train_session_record(
        cal_plan,
        cal_history,
        TrainSessionOutcome(
            "policy_complete",
            None,
            _EXPECTED_SAFETY_BOUND,
            10_000_000,
            15_000_000,
            _SHA,
        ),
    )
    frozen = freeze_calibration(cal_record, 4)
    assert frozen == {"W": 1, "R_warm": 2, "N": 1, "L": 4}

    # When: scored start runs warm rounds plus 3 measured RUN(1)s that cross the 900s cap
    scored_plan = TrainSessionPlan("score", budget, 1, 2, 1, measured_intervals=3)
    limits = TrainSessionLimits(allowance=8, prior_scored_run_ns=0)
    history = [
        TrainExchange("warm", 1, 350_000_000_000),
        TrainExchange("warm", 1, 350_000_000_000),
    ]
    assert train_policy_step(scored_plan, history, limits) == ("measured", 1)
    history.append(TrainExchange("measured", 1, 500_000_000_000))
    assert train_policy_step(scored_plan, history, limits) == ("measured", 1)
    history.append(TrainExchange("measured", 1, 500_000_000_000))
    assert train_policy_step(scored_plan, history, limits) == "scored_run_budget_seconds"

    # Then: partial scored RUN(1) intervals retain scored_outside_plan_limits
    slow_records: list[JsonObject] = [
        derive_train_session_record(
            scored_plan,
            [
                TrainExchange("warm", 1, 350_000_000_000),
                TrainExchange("warm", 1, 350_000_000_000),
                TrainExchange("measured", 1, 450_000_000_000 + idx * 1_000_000_000),
            ],
            TrainSessionOutcome(
                "scored_run_budget_seconds",
                "scored_run_budget_seconds",
                8,
                10_000_000,
                15_000_000,
                _SHA,
            ),
        )
        for idx in range(_SLOW_COMPLETED_COUNT)
    ]
    slow_intervals: list[JsonValue] = [
        {"sample": {"session_time_budget": rec}} for rec in slow_records
    ]
    slow_meta: JsonObject = {
        "calibration": {"sample": {"session_time_budget": cal_record}},
        "frozen": frozen,
        "limit_reason": "scored_run_budget_seconds",
        "intervals": slow_intervals,
    }
    fg = check_finish_growth(frozen, None, slow_records)
    rep = assess_train_repeatability(slow_records, declared_repeatable=True)
    assert (
        train_point_outcome(slow_meta, fg, rep, _STANDARD_INTERVALS) == "scored_outside_plan_limits"
    )


def test_should_disqualify_on_repeatability_mismatch_or_wide_spread_when_scoring() -> None:
    # Given: complete 3x3 single-step starts with repeatability mismatch or spread > 10%
    frozen: JsonObject = {"W": 1, "R_warm": 6, "N": 1, "L": 9}
    mismatched_records: list[JsonObject] = [
        {
            "final_state_digest": _SHA if idx < _MISMATCH_INDEX else _SHA_ALT,
            "completed_total_work": 9,
            "measured_work_count": 1,
            "measured_duration_ns": 10_000_000_000,
            "measured_intervals_ns": [10_000_000_000, 10_000_000_000, 10_000_000_000],
            "measured_interval_count": 3,
            "finish_duration_ns": 5_000_000,
            "over_time_budget": None,
            "warm_stable": True,
        }
        for idx in range(_STANDARD_STARTS)
    ]
    clean_cal: JsonObject = {"warm_end": "stable", "over_time_budget": None}
    rep_meta: JsonObject = {
        "calibration": {"sample": {"session_time_budget": clean_cal}},
        "frozen": frozen,
        "limit_reason": None,
        "intervals": [{"sample": {"session_time_budget": rec}} for rec in mismatched_records],
    }
    wide_records: list[JsonObject] = [
        {
            "final_state_digest": _SHA,
            "completed_total_work": 9,
            "measured_work_count": 1,
            "measured_duration_ns": 10_000_000_000,
            "measured_intervals_ns": (
                [10_000_000_000, 10_000_000_000, 10_000_000_000]
                if idx < _MISMATCH_INDEX
                else [10_000_000_000, 10_000_000_000, 12_000_000_000]
            ),
            "measured_interval_count": 3,
            "finish_duration_ns": 5_000_000,
            "over_time_budget": None,
            "warm_stable": True,
        }
        for idx in range(_STANDARD_STARTS)
    ]
    wide_meta: JsonObject = {
        **rep_meta,
        "intervals": [{"sample": {"session_time_budget": rec}} for rec in wide_records],
    }

    # When: assessing repeatability (including <2 comparable starts) and precision spread outcomes
    fg = check_finish_growth(frozen, None, mismatched_records)
    rep_decl = assess_train_repeatability(mismatched_records, declared_repeatable=True)
    rep_obs = assess_train_repeatability(mismatched_records, declared_repeatable=False)
    rep_single = assess_train_repeatability(mismatched_records[:1], declared_repeatable=True)

    # Then: declared mismatch and wide spread disqualify, <2 starts is not_assessed
    assert rep_decl["mismatch_observed"] is True and rep_decl["comparison_status"] == "mismatch"
    assert rep_obs["mismatch_observed"] is True and rep_obs["digest_scope"] == "final_state"
    assert rep_single["comparison_status"] == "not_assessed" and rep_single["all_match"] is None
    assert train_point_outcome(rep_meta, fg, rep_decl, _STANDARD_INTERVALS) == "scored_unqualified"
    assert train_point_outcome(rep_meta, fg, rep_obs, _STANDARD_INTERVALS) == "scored"
    assert train_point_outcome(wide_meta, fg, rep_obs, _STANDARD_INTERVALS) == "scored_unqualified"
    with pytest.raises(BenchmarkError) as err_missing_iv:
        train_point_outcome(
            {"calibration": rep_meta["calibration"], "frozen": rep_meta["frozen"]},
            fg,
            rep_obs,
            _STANDARD_INTERVALS,
        )
    assert err_missing_iv.value.code == "BENCH_SESSION_REPLAY"


def test_should_read_protocol_repeatability_rows_when_capabilities_match_or_fail() -> None:
    # Given: repeatable, non-repeatable, and malformed capability repeatability tables
    execution: JsonObject = {"engine_id": "dotnet_educational", "device_id": "host_cpu"}
    caps_rep: JsonObject = {
        "repeatability": [
            {"resolved_execution": execution, "declaration": "repeatable", "status": "not_assessed"}
        ]
    }
    caps_nonrep: JsonObject = {
        "repeatability": [
            {
                "resolved_execution": execution,
                "declaration": "not_repeatable",
                "status": "mismatched",
            }
        ]
    }
    broken_cases: tuple[JsonObject, ...] = (
        {"repeatability": []},
        {
            "repeatability": [
                {"resolved_execution": execution, "declaration": "bogus", "status": "not_assessed"}
            ]
        },
    )

    # When: reading the declared repeatability flag for each capability table
    is_rep = route_repeatability_declared(caps_rep, execution)
    is_nonrep = route_repeatability_declared(caps_nonrep, execution)

    # Then: valid declarations return booleans and missing or invalid rows refuse fail-closed
    assert is_rep is True
    assert is_nonrep is False
    for broken_caps in broken_cases:
        with pytest.raises(BenchmarkError) as caught:
            route_repeatability_declared(broken_caps, execution)
        assert caught.value.code == "BENCH_ROUTE_CAPABILITY"


def _slow_budget_context(store: FileStore, bundle: Path, params: JsonObject) -> MeasurementContext:
    return MeasurementContext(
        root=bundle.parent,
        store=store,
        bundle=bundle,
        plan=cast(BenchmarkPlan, SimpleNamespace(measurement_parameters=params)),
        cell=cast(
            BenchmarkCell,
            SimpleNamespace(
                engine_id="dotnet_educational",
                requested_execution={"target_id": "cpu", "device_id": "host_cpu"},
            ),
        ),
        profile={
            "workload_configuration": {"batch_size": 1},
            "steps": [
                {
                    "input": {"byte_count": 16, "sha256": _SHA},
                    "target": {"byte_count": 16, "sha256": _SHA_ALT},
                }
            ],
        },
        expected={"job_id": "job-1", "cell_id": "cell-1", "result_identity": _SHA},
        binding={
            **SOURCE_BINDING,
            "executable_sha256": _SHA,
            "build_outputs": [],
            "runtime_inputs": [],
            "gpu_device_path": None,
            "prior_accepted_route_evidence_bound": False,
        },
        lock={"lock_id": "test"},
        worker=cast(WorkerClient, SimpleNamespace()),
        attempt_id="a1",
        history=[],
        session_start=healthy_boundary(),
    )


def _slow_budget_sample(stage: str, params: JsonObject) -> JsonObject:
    budget = TrainTimeBudget.from_parameters(params)
    if stage == "calibration":
        rec = derive_train_session_record(
            TrainSessionPlan("calibration", budget),
            [
                TrainExchange("ramp", 1, 15_000_000_000),
                TrainExchange("warm", 1, 15_000_000_000),
            ],
            TrainSessionOutcome("policy_complete", None, 2048, 1_000, 1_000, _SHA),
        )
    else:
        rec = derive_train_session_record(
            TrainSessionPlan("score", budget, 1, 2, 1, measured_intervals=3),
            [
                TrainExchange("warm", 1, 15_000_000_000),
                TrainExchange("warm", 1, 15_000_000_000),
                TrainExchange("measured", 1, 14_000_000_000),
                TrainExchange("measured", 1, 14_000_000_000),
            ],
            TrainSessionOutcome(
                "scored_run_budget_seconds", "scored_run_budget_seconds", 5, 1_000, 1_000, _SHA
            ),
        )
    mem: JsonObject = {
        "measurement_origin": "external_harness_os_and_driver",
        "figures_summed": False,
        "main_memory": {
            "status": "observed",
            "value_bytes": 65536,
            "per_session_bytes": [65536],
            "clear_refs_reset_applied": True,
            "sample_count": 1,
            "attempt_count": 1,
            "failure_count": 0,
            "scope": "steady_step_post_warmup_vmhwm_after_clear_refs_reset",
            "reason": None,
        },
        "gpu_memory": None,
    }
    return {"session_time_budget": rec, "external_memory": mem}


def test_should_retain_partial_intervals_when_scored_run_budget_triggers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: scored_run_budget_seconds=25 and a slow W=1, N=1 start taking 28s across 2 intervals
    params = valid_train_parameters(cycle_length=1)
    require_object(params["session_time_budget"], "b").update(
        scored_run_budget_seconds=25,
        warm_maximum_ns=20_000_000_000,
        warm_time_cap_seconds=25,
    )
    calls: list[tuple[str, int]] = []
    store = FileStore(tmp_path / "state")
    try:
        bundle = store.create_directory(Path("slow-budget"))
        ctx = _slow_budget_context(store, bundle, params)

        def fake_exec(
            _c: MeasurementContext, _s: JsonObject, pos: JsonObject, _l: int
        ) -> JsonObject:
            stage = str(pos["stage"])
            calls.append((stage, int(str(pos["ordinal"]))))
            return _slow_budget_sample(stage, params)

        # When: collecting a point whose first scored start crosses scored_run_budget_seconds
        monkeypatch.setattr(
            "kamerton_benchmark.train_session.collection.authenticated_route_repeatability",
            lambda *_args: True,
        )
        collector = TrainSessionCollector(
            ctx,
            {},
            fake_exec,
            lambda _e, _b, _l: healthy_boundary(),
        )
        out = collector.collect()
    finally:
        store.close()

    # Then: calibration and start 0 run, start 1 stops before launch, and 2 intervals are retained
    meta = require_object(out["train_session"], "ts")
    assert calls == [("calibration", 0), ("score", 0)]
    assert meta["outcome"] == "scored_outside_plan_limits"
    assert meta["limit_reason"] == "scored_run_budget_seconds"
    assert len(require_array(meta["intervals"], "intervals")) == 1
