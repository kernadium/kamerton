"""Tests for benchmark duration schedules, warm-up guard, and interval telemetry."""

from __future__ import annotations

import copy
from decimal import Decimal
from pathlib import Path

import pytest
from forward_session.support import time_budget_parameters
from kamerton_benchmark.forward_session.time_budget import (
    Exchange,
    SessionPlan,
    TimeBudget,
    scored_allowance,
    validate_time_budget,
)
from kamerton_benchmark.forward_session.time_budget import warm_stop as forward_warm_stop
from kamerton_benchmark.forward_session.time_budget_session import (
    SessionLimits,
    derive_session_record,
    policy_step,
)
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.exclusive_gpu import exclusive_gpu_lease
from kamerton_benchmark.machine.interval_telemetry import (
    observe_gpu_clock,
    observe_interval_telemetry,
    observe_package_power,
    parse_amdgpu_dpm_sclk_mhz,
    summarize_environment_telemetry,
)
from kamerton_benchmark.machine.measurement_fitness import diagnostic_environment
from kamerton_benchmark.time_budget.duration_schedule import (
    CensoredProgress,
    DurationReportSpec,
    StartIntervalSchedule,
    StartObservation,
    balanced_interval_schedule,
    build_censored_outcome,
    collect_session_duration_extensions,
    parse_start_schedule,
    summarize_start_intervals,
)
from kamerton_benchmark.train_session.parameters import (
    TrainTimeBudget,
    scored_work_limit,
    validate_train_session_parameters,
)
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionPlan,
    freeze_calibration,
    train_point_outcome,
    warm_stop,
)
from kamerton_benchmark.train_session.session import (
    TrainSessionOutcome,
    derive_train_session_record,
)

from train_session.test_train_session_policy import valid_train_parameters

_REPO_ROOT = Path(__file__).resolve().parents[4]
_SECOND_NS = 1_000_000_000
_STANDARD_INTERVALS = 9
_EIGHT_INTERVALS = 8
_THREE_STARTS = 3
_PARTIAL_INTERVALS = 5
_FORWARD_LOAD_CAP = 600
_TRAIN_LOAD_CAP = 600
_EXPECTED_TRAIN_LIMIT = 26
_TWO_ROUNDS = 2
_THREE_ROUNDS = 3
_SIX_ROUNDS = 6
_WARM_TIME_CAP_SECONDS = 600
_FORWARD_SCORED_CAP = 600
_TRAIN_SCORED_CAP = 900
_IDLE_SCLK_MHZ = 600
_PEAK_SCLK_MHZ = 2900


def test_should_resolve_standard_3x3_schedule_when_required_parameters_are_configured() -> None:
    # Given: Standard forward and train measurement parameters with 3x3 schedule and budgets.
    forward_params = time_budget_parameters()
    train_params = valid_train_parameters(cycle_length=8)
    # When: Validating and resolving both budgets.
    forward_budget = TimeBudget.from_parameters(forward_params)
    train_budget = TrainTimeBudget.from_parameters(train_params)
    # Then: Both use 3 starts x 3 intervals, 6 minimum warm rounds, and explicit soft budgets.
    assert forward_budget.interval_count == _STANDARD_INTERVALS
    assert forward_budget.starts_per_point == _THREE_STARTS
    assert forward_budget.interval_schedule == (3, 3, 3)
    assert forward_budget.load_compile_budget_seconds == _FORWARD_LOAD_CAP
    assert forward_budget.scored_run_budget_seconds == _FORWARD_SCORED_CAP
    assert forward_budget.min_warm_rounds == _SIX_ROUNDS
    assert forward_budget.warm_time_cap_seconds == _WARM_TIME_CAP_SECONDS
    assert train_budget.interval_count == _STANDARD_INTERVALS
    assert train_budget.starts_per_point == _THREE_STARTS
    assert train_budget.interval_schedule == (3, 3, 3)
    assert train_budget.load_compile_budget_seconds == _TRAIN_LOAD_CAP
    assert train_budget.scored_run_budget_seconds == _TRAIN_SCORED_CAP
    assert train_budget.min_warm_rounds == _SIX_ROUNDS
    assert train_budget.warm_time_cap_seconds == _WARM_TIME_CAP_SECONDS


def test_should_support_multi_interval_schedules_when_start_counts_are_configured() -> None:
    # Given: 3x3 schedules for forward and training sessions plus general schedule helper.
    forward_params = copy.deepcopy(time_budget_parameters())
    train_params = copy.deepcopy(valid_train_parameters(cycle_length=8))
    validate_time_budget(forward_params)
    validate_train_session_parameters(train_params)
    fwd_budget = TimeBudget.from_parameters(forward_params)
    trn_budget = TrainTimeBudget.from_parameters(train_params)

    # When: Running one forward scored start with 3 measured intervals.
    assert balanced_interval_schedule(_EIGHT_INTERVALS, _THREE_STARTS) == (3, 3, 2)
    assert balanced_interval_schedule(_STANDARD_INTERVALS, _THREE_STARTS) == (3, 3, 3)
    assert fwd_budget.interval_schedule == (3, 3, 3)
    assert trn_budget.interval_schedule == (3, 3, 3)

    fwd_allowance = scored_allowance((2, 10, 1), _SECOND_NS, fwd_budget, measured_intervals=3)
    fwd_plan = SessionPlan(
        "score", fwd_budget, round_work=2, measured_work=10, measured_intervals=3
    )
    fwd_history = [Exchange("warm", 2, _SECOND_NS) for _ in range(_SIX_ROUNDS)]
    limits = SessionLimits(int(str(fwd_allowance["session_work_limit"])), prior_scored_run_ns=0)
    for step_index in range(_THREE_ROUNDS):
        step = policy_step(fwd_plan, fwd_history, limits)
        assert step == ("measured", 10)
        fwd_history.append(Exchange("measured", 10, 2 * _SECOND_NS + step_index * 1000))
    assert policy_step(fwd_plan, fwd_history, limits) == "policy_complete"
    fwd_record = derive_session_record(
        fwd_plan, fwd_history, ("policy_complete", False, None), (limits.allowance, 100)
    )
    # Then: The derived record retains all 3 measured interval durations in exact order.
    assert fwd_record["measured_interval_count"] == _THREE_ROUNDS
    assert fwd_record["measured_intervals_ns"] == [
        2 * _SECOND_NS,
        2 * _SECOND_NS + 1000,
        2 * _SECOND_NS + 2000,
    ]


def test_should_weight_starts_equally_when_summarizing_uneven_interval_schedule() -> None:
    # Given: A 3-start train budget and unequal start distributions across a 3/3/2 schedule.
    train_params = copy.deepcopy(valid_train_parameters(cycle_length=8))
    trn_budget = TrainTimeBudget.from_parameters(train_params)

    # When: Running a 2-interval train start and summarizing all 8 intervals across 3 starts.
    trn_limit = scored_work_limit(2, 3, 10, 8, measured_intervals=2)
    assert trn_limit == _EXPECTED_TRAIN_LIMIT
    trn_plan = TrainSessionPlan(
        "score",
        trn_budget,
        round_work=2,
        warm_round_count=3,
        measured_work=10,
        measured_intervals=2,
    )
    trn_history = [
        *[TrainExchange("warm", 2, _SECOND_NS) for _ in range(_THREE_ROUNDS)],
        TrainExchange("measured", 10, 5_000_000_000),
        TrainExchange("measured", 10, 5_050_000_000),
    ]
    assert trn_plan.next_run(trn_history) is None
    trn_record = derive_train_session_record(
        trn_plan,
        trn_history,
        TrainSessionOutcome("policy_complete", None, trn_limit, 100, 50, "a" * 64),
    )
    assert trn_record["measured_interval_count"] == _TWO_ROUNDS
    assert trn_record["measured_intervals_ns"] == [5_000_000_000, 5_050_000_000]

    # Then: Equal-start medians [100, 200, 250] -> 200 while unweighted all-8 median -> 175.
    schedule = StartIntervalSchedule(_THREE_STARTS, (3, 3, 2), _EIGHT_INTERVALS)
    summary = summarize_start_intervals(
        schedule,
        [
            StartObservation(
                0,
                10,
                (1000, 1000, 1000),
                (Decimal(100), Decimal(100), Decimal(100)),
                None,
                (),
                None,
                True,
            ),
            StartObservation(
                1,
                10,
                (1500, 2000, 2000),
                (Decimal(150), Decimal(200), Decimal(200)),
                None,
                (),
                None,
                True,
            ),
            StartObservation(
                2, 10, (2500, 2500), (Decimal(250), Decimal(250)), None, (), None, True
            ),
        ],
    )
    assert summary["weighting"] == "equal_start_weight"
    assert summary["completed_starts"] == _THREE_STARTS
    assert summary["completed_intervals"] == _EIGHT_INTERVALS
    assert summary["all_intervals_retained"] is True
    assert summary["equal_start_weighted_median_ns"] == "200"
    assert summary["all_interval_median_ns"] == "175"
    starts = require_array(summary["starts"], "starts")
    assert len(starts) == _THREE_STARTS
    assert require_object(starts[1], "start 1")["range_over_median"] == "0.25"


def test_should_reject_inconsistent_schedule_and_emit_censored_summaries_when_bounded() -> None:
    # Given: Bad schedule sums and lengths.
    with pytest.raises(BenchmarkError, match="sum to interval_count"):
        parse_start_schedule(
            {"starts_per_point": _THREE_STARTS, "interval_schedule": [3, 3, 3]},
            _EIGHT_INTERVALS,
        )
    with pytest.raises(BenchmarkError, match=r"len\(interval_schedule\)"):
        parse_start_schedule(
            {"starts_per_point": 2, "interval_schedule": [3, 3, 2]},
            _EIGHT_INTERVALS,
        )

    # When: Building censored outcomes for partial vs zero-interval budget stops.
    partial = build_censored_outcome(
        "scored_run_budget_seconds",
        CensoredProgress(2, _THREE_STARTS, _PARTIAL_INTERVALS, _STANDARD_INTERVALS, 50),
    )
    zero_timed = build_censored_outcome(
        "load_compile_budget_seconds",
        CensoredProgress(0, _THREE_STARTS, 0, _STANDARD_INTERVALS, 0),
    )
    # Then: Budget stops stay distinct from engine errors and never emit too_slow or cache fields.
    assert partial is not None
    assert partial["label"] == "partial_estimate"
    assert partial["is_engine_error"] is False
    assert partial["completed_intervals"] == _PARTIAL_INTERVALS
    assert zero_timed is not None
    assert zero_timed["label"] == "stopped_within_plan_limits"
    assert zero_timed["is_engine_error"] is False

    spec = DurationReportSpec(
        schedule=StartIntervalSchedule(_THREE_STARTS, (3, 3, 3), _STANDARD_INTERVALS),
        limit_reason="scored_run_budget_seconds",
    )
    ext = collect_session_duration_extensions(
        spec,
        [
            {
                "sample": {
                    "session_time_budget": {
                        "measured_work_count": 1,
                        "measured_intervals_ns": [100, 101, 102],
                        "completed_total_work": 15,
                    }
                }
            },
            {
                "sample": {
                    "session_time_budget": {
                        "measured_work_count": 1,
                        "measured_intervals_ns": [103, 104],
                        "completed_total_work": 10,
                    }
                }
            },
        ],
        [[Decimal(100), Decimal(101), Decimal(102)], [Decimal(103), Decimal(104)]],
    )
    assert require_object(ext["censored_outcome"], "censored")["label"] == "partial_estimate"
    assert "compile_cache_summary" not in ext


def _scored_warm_obs(step_ns: int, warm_stable: bool) -> JsonObject:
    return {
        "sample": {
            "session_time_budget": {
                "measured_work_count": 1,
                "measured_duration_ns": step_ns,
                "measured_intervals_ns": [step_ns, step_ns, step_ns],
                "measured_interval_count": 3,
                "finish_duration_ns": 1000,
                "warm_stable": warm_stable,
                "over_time_budget": None,
            }
        }
    }


def test_should_allow_min_warm_rounds_before_maximum_when_warmups_are_slow() -> None:
    # Given: A steady 15.2s/step engine under min_warm_rounds=6 vs a 350s/step engine hitting cap.
    step_ns = 15_200_000_000
    slow_step_ns = 350_000_000_000
    train_budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=1))
    fwd_budget = TimeBudget.from_parameters(time_budget_parameters())

    # When: Checking warm_stop on still-settling rounds across warm_maximum_ns (30s) until round 6.
    two_rounds = [step_ns, step_ns]
    five_unsettled = [
        25_000_000_000,
        19_000_000_000,
        18_000_000_000,
        15_200_000_000,
        15_200_000_000,
    ]
    six_settled = [*five_unsettled, step_ns]
    six_unsettled = [*five_unsettled, 20_000_000_000]
    capped_rounds = [slow_step_ns, slow_step_ns]

    # Then: warm_maximum_ns (30s) waits until 6 warm rounds complete; warm_time_cap stops slow runs.
    assert warm_stop(two_rounds, sum(two_rounds), train_budget) is None
    assert warm_stop(five_unsettled, sum(five_unsettled), train_budget) is None
    assert warm_stop(six_settled, sum(six_settled), train_budget) == "stable"
    assert warm_stop(six_unsettled, sum(six_unsettled), train_budget) == "not_stable_at_maximum"
    assert warm_stop(capped_rounds, sum(capped_rounds), train_budget) == "warm_time_cap"
    assert forward_warm_stop(two_rounds, sum(two_rounds), fwd_budget) is None
    assert forward_warm_stop(five_unsettled, sum(five_unsettled), fwd_budget) is None
    assert forward_warm_stop(six_settled, sum(six_settled), fwd_budget) == "stable"
    assert forward_warm_stop(capped_rounds, sum(capped_rounds), fwd_budget) == "warm_time_cap"
    cal_capped: JsonObject = {
        "warm_round_work_count": 1,
        "warm_rounds_ns": list(capped_rounds),
        "calibrated_work_count": 1,
        "warm_end": "warm_time_cap",
        "over_time_budget": None,
    }
    cal_stable: JsonObject = {
        "warm_round_work_count": 1,
        "warm_rounds_ns": list(six_settled),
        "calibrated_work_count": 1,
        "warm_end": "stable",
        "over_time_budget": None,
    }
    frozen_capped = freeze_calibration(cal_capped, 1)
    frozen_stable = freeze_calibration(cal_stable, 1)
    assert frozen_capped is not None and frozen_capped["R_warm"] == _TWO_ROUNDS
    assert frozen_stable is not None and frozen_stable["R_warm"] == _SIX_ROUNDS
    finish_ok: JsonObject = {"status": "not_applicable_single_step"}
    rep_ok: JsonObject = {"declared_repeatable": False, "mismatch_observed": False}
    capped_outcome = train_point_outcome(
        {
            "frozen": frozen_capped,
            "limit_reason": None,
            "calibration": {"sample": {"session_time_budget": cal_capped}},
            "intervals": [_scored_warm_obs(step_ns, False) for _ in range(_THREE_STARTS)],
        },
        finish_ok,
        rep_ok,
        _STANDARD_INTERVALS,
    )
    stable_outcome = train_point_outcome(
        {
            "frozen": frozen_stable,
            "limit_reason": None,
            "calibration": {"sample": {"session_time_budget": cal_stable}},
            "intervals": [_scored_warm_obs(step_ns, True) for _ in range(_THREE_STARTS)],
        },
        finish_ok,
        rep_ok,
        _STANDARD_INTERVALS,
    )
    assert capped_outcome == "scored_unqualified" and stable_outcome == "scored"


def test_should_observe_gpu_clock_and_power_telemetry_when_sysfs_present_or_absent(
    tmp_path: Path,
) -> None:
    # Given: Populated sysfs with amdgpu pp_dpm_sclk, PPT power1_average, AC supply, vs empty root.
    sys_full = tmp_path / "sys-full"
    card = sys_full / "class/drm/card1/device"
    hwmon = card / "hwmon/hwmon4"
    hwmon.mkdir(parents=True)
    (card / "pp_dpm_sclk").write_text("0: 600Mhz \n1: 2900Mhz *\n", encoding="ascii")
    (hwmon / "power1_label").write_text("PPT\n", encoding="ascii")
    (hwmon / "power1_average").write_text("55750000\n", encoding="ascii")
    ac = sys_full / "class/power_supply/AC"
    ac.mkdir(parents=True)
    (ac / "type").write_text("Mains\n", encoding="ascii")
    (ac / "online").write_text("1\n", encoding="ascii")
    (sys_full / "class/platform-profile/platform-profile-0").mkdir(parents=True)
    (sys_full / "class/platform-profile/platform-profile-0/profile").write_text(
        "performance\n", encoding="ascii"
    )
    sys_empty = tmp_path / "sys-empty"
    sys_empty.mkdir()

    # When: Observing clock, power, diagnostic_environment, and graceful fallback.
    assert parse_amdgpu_dpm_sclk_mhz("0: 600Mhz *\n1: 1100Mhz \n") == _IDLE_SCLK_MHZ
    full = observe_interval_telemetry(sys_full)
    degraded = observe_interval_telemetry(sys_empty)
    gpu_lock = tmp_path / "gpu.lock"
    gpu_lock.touch()
    with exclusive_gpu_lease("telemetry-test", lock_path=gpu_lock):
        diag = diagnostic_environment(sys_full, include_gpu=True)
    env_summary = summarize_environment_telemetry(
        [
            {
                "sensors": [
                    {
                        "source": str(card / "pp_dpm_sclk"),
                        "values": ["0: 600Mhz \n1: 2900Mhz *", "0: 600Mhz \n1: 2700Mhz *"],
                    },
                    {"source": str(hwmon / "power1_average"), "values": [55_000_000, 65_000_000]},
                ]
            }
        ],
    )

    # Then: Sensors report MHz/watts with units and coverage; absent sysfs stays unavailable.
    assert observe_gpu_clock(sys_full)["mhz"] == _PEAK_SCLK_MHZ
    assert observe_package_power(sys_full)["watts"] == "55.75"
    assert require_object(full["gpu_clock"], "clock")["mhz"] == _PEAK_SCLK_MHZ
    assert require_object(full["package_power"], "power")["watts"] == "55.75"
    assert require_object(degraded["gpu_clock"], "clock")["status"] == "unavailable"
    assert require_object(degraded["package_power"], "power")["status"] == "unavailable"
    assert any(
        str(require_object(sensor, "sensor")["source"]).endswith("power1_average")
        for sensor in require_array(diag["sensors"], "sensors")
    )
    clock_summary = require_object(env_summary["gpu_clock"], "clock")
    power_summary = require_object(env_summary["package_power"], "power")
    assert clock_summary["median_mhz"] == "2800" and clock_summary["units"] == "MHz"
    assert power_summary["median_watts"] == "60" and power_summary["units"] == "W"
    assert power_summary["coverage"] == "processor_package_cpu_and_gpu"
