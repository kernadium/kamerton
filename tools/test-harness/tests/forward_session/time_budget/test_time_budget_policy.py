"""Forward time-budget decisions from synthetic acknowledgements, not engine timing evidence."""

import copy

import pytest
from kamerton_benchmark.forward_session.scaling_check import (
    scaling_check,
    verify_scaling_check,
)
from kamerton_benchmark.forward_session.time_budget import (
    SESSION_FORWARD_SAFETY_BOUND,
    Exchange,
    SessionPlan,
    TimeBudget,
    scored_allowance,
    settling_round,
    validate_time_budget,
    warm_rounds,
    warm_slowdown,
    warm_stop,
)
from kamerton_benchmark.forward_session.time_budget_session import (
    SessionLimits,
    derive_session_record,
    policy_step,
)
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject

from ..support import time_budget_parameters

_MILLISECOND = 1_000_000
_ROUND_WORK = 128
_MEASURED_WORK = 1024
_SETTLED_ROUND = 5
_MAXIMUM_CYCLE = 2045
_CPP_HIP_WORK = 512


def _budget() -> TimeBudget:
    return TimeBudget.from_parameters(time_budget_parameters())


def _drive(plan: SessionPlan, durations: dict[str, list[int]]) -> list[Exchange]:
    """Feed the plan's own commands with scripted durations per phase until it stops."""
    history: list[Exchange] = []
    remaining = {phase: list(values) for phase, values in durations.items()}
    while (step := plan.next_run(history)) is not None:
        phase, work = step
        history.append(Exchange(phase, work, remaining[phase].pop(0)))
    return history


def test_should_stop_warm_up_as_stable_when_minimum_time_passed_and_last_three_agree() -> None:
    # Given: Ten 300 ms rounds within the ratio; the minimum is 2 s of warm time.
    budget = _budget()
    rounds = [300 * _MILLISECOND] * 10
    # When: The stop rule is asked after each round.
    stops = [warm_stop(rounds[:count], sum(rounds[:count]), budget) for count in range(1, 11)]
    # Then: It keeps warming until 2 s of warm time, then stops as stable at the seventh round.
    assert stops[:6] == [None] * 6
    assert stops[6] == "stable"


def test_should_keep_warming_past_twenty_rounds_when_rounds_never_agree() -> None:
    # Given: Alternating 100 ms and 200 ms rounds never fall within the 1.10 ratio.
    budget = _budget()
    rounds = [(100 if index % 2 else 200) * _MILLISECOND for index in range(400)]
    # When: The stop rule is asked at 25 rounds and at the warm maximum.
    early = warm_stop(rounds[:25], sum(rounds[:25]), budget)
    late = warm_stop(rounds, sum(rounds), budget)
    # Then: No round count stops warm-up; only the time maximum ends it, as not stable.
    assert early is None
    assert late == "not_stable_at_maximum"


def test_should_ramp_then_warm_then_calibrate_when_a_calibration_session_runs() -> None:
    # Given: 1 ms per forward, a 100 ms round target and a 1 s interval target.
    budget = _budget()
    plan = SessionPlan("calibration", budget)
    ramp = [count * _MILLISECOND for count in (1, 2, 4, 8, 16, 32, 64, 128)]
    # When: The plan runs on these durations: rounds of 128 forwards take 128 ms each.
    history = _drive(
        plan,
        {
            "ramp": ramp,
            "warm": [128 * _MILLISECOND] * 40,
            "calibration": [
                64 * _MILLISECOND,
                128 * _MILLISECOND,
                256 * _MILLISECOND,
                512 * _MILLISECOND,
                1024 * _MILLISECOND,
            ],
        },
    )
    # Then: The ramp doubles to the first RUN reaching 100 ms, which is the warm round W = 128.
    assert [item.work for item in history if item.phase == "ramp"] == [
        1,
        2,
        4,
        8,
        16,
        32,
        64,
        128,
    ]
    assert {item.work for item in history if item.phase == "warm"} == {128}
    # Calibration starts at max(1, W // 2) on warm steps and doubles until reaching 1 s.
    assert [item.work for item in history if item.phase == "calibration"] == [
        64,
        128,
        256,
        512,
        1024,
    ]
    rounds = warm_rounds(history, budget.round_target_ns)
    assert rounds[0] == 128 * _MILLISECOND and len(rounds) >= budget.stable_last


def test_should_time_one_measured_run_after_stable_warm_up_when_a_scored_session_runs() -> None:
    # Given: W = 128 and N = 1024 frozen from calibration.
    plan = SessionPlan("score", _budget(), _ROUND_WORK, _MEASURED_WORK)
    # When: Every round takes 300 ms.
    history = _drive(plan, {"warm": [300 * _MILLISECOND] * 40, "measured": [1_100_000_000]})
    # Then: Warm rounds of W until stable after 2 s, then exactly one measured RUN of N.
    assert [item.phase for item in history].count("measured") == 1
    assert history[-1] == Exchange("measured", _MEASURED_WORK, 1_100_000_000)
    assert all(item.work == _ROUND_WORK for item in history[:-1])


def test_should_flag_slowdown_when_settled_rounds_exceed_fastest_earlier_round() -> None:
    # Given: A fast first round followed by slower settled rounds.
    budget = _budget()
    rounds = [218, 254, 256, 255]
    # When: The settled window is compared with the fastest earlier round.
    flagged = warm_slowdown(rounds, budget)
    steady = warm_slowdown([250, 254, 256, 255], budget)
    # Then: 255 / 218 exceeds 1.10 and is flagged; 255 / 250 is not.
    assert flagged is not None and flagged["flagged"] is True
    assert steady is not None and steady["flagged"] is False


def test_should_not_compare_slowdown_when_no_earlier_round_exists() -> None:
    # Given: Only the settled window itself.
    # When: The slowdown is asked for.
    result = warm_slowdown([218, 254, 256], _budget())
    # Then: There is no made-up denominator.
    assert result is None


def test_should_estimate_settling_when_later_windows_all_agree() -> None:
    # Given: Two slow cold rounds, then flat rounds.
    budget = _budget()
    rounds = [900, 600, 300, 301, 302, 300, 299]
    # When: The settling round is estimated.
    settled = settling_round(rounds, budget)
    unsettled = settling_round([300, 301, 302, 600], budget)
    # Then: Every window from the fifth round on agrees; a final unstable window has none.
    assert settled == _SETTLED_ROUND
    assert unsettled is None


def test_should_reserve_measured_work_when_allowance_binds_a_scored_warm_round() -> None:
    # Given: A scored session whose allowance leaves room for N but not for another W plus N.
    plan = SessionPlan("score", _budget(), 100, 1000)
    history = [Exchange("warm", 100, 50 * _MILLISECOND)] * 3
    limits = SessionLimits(allowance=1350, prior_scored_run_ns=0)
    # When: The next step is chosen early in the session.
    step = policy_step(plan, history, limits)
    # Then: Warm-up ends by the allowance and the measured RUN still runs.
    assert step == ("measured", 1000)


@pytest.mark.parametrize(
    ("prior_scored_ns", "session_measured_ns", "expected"),
    [
        pytest.param(
            600 * 1_000_000_000,
            [],
            "scored_run_budget_seconds",
            id="prior-starts-reached-cap",
        ),
        pytest.param(
            400 * 1_000_000_000,
            [200 * 1_000_000_000],
            "scored_run_budget_seconds",
            id="in-start-interval-reached-cap",
        ),
    ],
)
def test_should_stop_scored_intervals_when_scored_run_budget_is_reached(
    prior_scored_ns: int, session_measured_ns: list[int], expected: str
) -> None:
    # Given: A multi-interval scored start whose cumulative scored RUN time reaches 600 s.
    plan = SessionPlan("score", _budget(), _ROUND_WORK, _MEASURED_WORK, measured_intervals=3)
    history = [
        *[Exchange("warm", _ROUND_WORK, 300 * _MILLISECOND)] * 7,
        *[Exchange("measured", _MEASURED_WORK, dur) for dur in session_measured_ns],
    ]
    limits = SessionLimits(SESSION_FORWARD_SAFETY_BOUND, prior_scored_run_ns=prior_scored_ns)
    # When: The next step is chosen after completing warm-up or an earlier interval.
    step = policy_step(plan, history, limits)
    # Then: The session stops with scored_run_budget_seconds without launching another interval.
    assert step == expected


def test_should_bound_scored_allowance_from_calibration_when_rounds_are_fast() -> None:
    # Given: A 600 s warm time cap and a fastest calibration round of 100 ms.
    budget = _budget()
    # When: The scored allowance is computed for W = 128 and N = 1024 across 3 intervals.
    allowance = scored_allowance((128, 1024, 1), 100 * _MILLISECOND, budget, measured_intervals=3)
    # Then: Rounds are capped at MAXIMUM_WARM_ROUNDS (4096), plus 3 * N.
    assert allowance == {
        "session_work_limit": 128 * 4096 + 1024 * 3,
        "warm_round_limit": 4096,
        "clamped_to_safety_bound": False,
    }
    assert scored_allowance((1 << 20, 1, 1), 1, budget)["clamped_to_safety_bound"] is True
    # The allowance never falls below K, the engine's admission.
    assert scored_allowance((1, 1, 2045), 10**12, budget)["session_work_limit"] == _MAXIMUM_CYCLE


@pytest.mark.parametrize(
    ("change", "expected_code", "message"),
    [
        pytest.param(
            "both",
            "BENCH_SESSION_POLICY",
            "unknown forward session parameter fields: unknown_sampling",
            id="mixed-policies",
        ),
        pytest.param(
            "sampling",
            "BENCH_SCHEMA_FIELDS",
            "forward interval sampling fields differ",
            id="missing-start-schedule",
        ),
        pytest.param(
            "order",
            "BENCH_SCHEMA_TYPE",
            "warm maximum",
            id="maximum-below-minimum",
        ),
    ],
)
def test_should_refuse_forward_settings_when_a_rule_would_change(
    change: str, expected_code: str, message: str
) -> None:
    # Given: Valid forward parameters with one deliberate invalid edit.
    parameters: JsonObject = copy.deepcopy(time_budget_parameters())
    if change == "both":
        parameters["unknown_sampling"] = {}
    elif change == "sampling":
        parameters["sampling"] = {"interval_count": 8, "stable_last": 3, "stable_ratio_max": "1.10"}
    else:
        settings = parameters["session_time_budget"]
        assert isinstance(settings, dict)
        settings["warm_maximum_ns"] = 1
    # When: the forward settings are validated.
    # Then: validation refuses it.
    with pytest.raises(BenchmarkError, match=message) as caught:
        validate_time_budget(parameters)
    assert caught.value.code == expected_code


def _production_forward_parameters() -> JsonObject:
    parameters = copy.deepcopy(time_budget_parameters())
    settings = parameters["session_time_budget"]
    assert isinstance(settings, dict)
    settings["warm_round_target_ns"] = 500 * _MILLISECOND
    return parameters


def test_should_produce_doubling_pair_when_cpp_hip_batch1_calibrates() -> None:
    # Given: the exact cpp-hip batch-1 ramp/warm timings (W = 512, warm round ~983 ms, target 1 s)
    # under the production 500 ms warm-round target that previously stopped after one RUN at 512.
    parameters = _production_forward_parameters()
    budget = TimeBudget.from_parameters(parameters)
    plan = SessionPlan("calibration", budget)
    history = _drive(
        plan,
        {
            "ramp": [
                43_005_885,
                4_120_944,
                7_316_203,
                13_994_062,
                26_876_075,
                52_802_819,
                113_069_791,
                237_947_738,
                487_331_461,
                983_357_986,
            ],
            "warm": [983_927_721, 968_347_317],
            "calibration": [487_331_461, 1_045_727_975],
        },
    )
    record = derive_session_record(
        plan, history, ("policy_complete", False, None), (SESSION_FORWARD_SAFETY_BOUND, 100)
    )
    metadata: JsonObject = {"calibration": {"sample": {"session_time_budget": record}}}

    # When: scaling_check and verify_scaling_check inspect the retained calibration record.
    check = scaling_check(metadata, parameters)
    metadata["scaling_check"] = check
    verify_scaling_check(metadata, parameters)

    # Then: calibration starts at W // 2 = 256, doubles to 512, freezes N = 512, and passes scaling.
    assert [item.work for item in history if item.phase == "calibration"] == [256, 512]
    assert record["warm_round_work_count"] == _CPP_HIP_WORK
    assert record["calibrated_work_count"] == _CPP_HIP_WORK
    assert check["status"] == "within_band"
    assert check["smaller"] == {"work_count": 256, "duration_ns": 487_331_461}
    assert check["larger"] == {"work_count": 512, "duration_ns": 1_045_727_975}


def test_should_require_doubling_pair_when_w_ge_2_slows_down_and_keep_w1_exemption() -> None:
    # Given: (a) W = 4 where the first calibration RUN at W // 2 = 2 already hits 1 s under
    # slowdown, and (b) W = 1 where one forward already exceeds 1 s.
    parameters = _production_forward_parameters()
    budget = TimeBudget.from_parameters(parameters)
    plan = SessionPlan("calibration", budget)

    # When: driving W = 4 with a slow calibration[0] at 2, and W = 1 with a single slow forward.
    slowdown_history = _drive(
        plan,
        {
            "ramp": [150 * _MILLISECOND, 300 * _MILLISECOND, 600 * _MILLISECOND],
            "warm": [600 * _MILLISECOND] * 3,
            "calibration": [1_100 * _MILLISECOND, 2_200 * _MILLISECOND],
        },
    )
    truncated_record = derive_session_record(
        plan,
        slowdown_history[:-1],
        ("work_allowance", False, None),
        (SESSION_FORWARD_SAFETY_BOUND, 100),
    )
    w1_history = _drive(
        plan,
        {
            "ramp": [1_200 * _MILLISECOND],
            "warm": [1_200 * _MILLISECOND] * 2,
        },
    )
    w1_record = derive_session_record(
        plan, w1_history, ("policy_complete", False, None), (SESSION_FORWARD_SAFETY_BOUND, 100)
    )

    # Then: W >= 2 takes the second doubled RUN (never freezing on 1 calibration RUN),
    # while W = 1 exceeding target finishes directly with calibrated_work_count = 1.
    assert [item.work for item in slowdown_history if item.phase == "calibration"] == [2, 4]
    assert truncated_record["calibrated_work_count"] is None
    assert [item.work for item in w1_history if item.phase == "calibration"] == []
    assert w1_record["warm_round_work_count"] == 1
    assert w1_record["calibrated_work_count"] == 1
    assert w1_record["warm_end"] == "stable"
