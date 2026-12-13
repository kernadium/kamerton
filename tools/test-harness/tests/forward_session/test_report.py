"""Synthetic elapsed/completed-work estimates retain all observations and metric limits."""

import copy
from pathlib import Path

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.forward_session.report import derive_session_report, interval_fitness
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_array,
    require_object,
    sha256_bytes,
)
from kamerton_benchmark.machine.measurement_memory import observer_qualification_failures
from kamerton_benchmark.measurement import measurement_replay
from kamerton_benchmark.measurement.measurement_parameters import energy_required_for_speed
from kamerton_benchmark.publication.wall_observation import SESSION_LOAD_BASIS, observe_wall
from ordinary_session_test_support import SOURCE_BINDING

from .support import synthetic_forward_raw, time_budget_parameters


def _interval_record(index: int, *, stage: str, ordinal: int) -> JsonObject:
    calibration = stage == "calibration"
    session_record: JsonObject = {
        "stage": stage,
        "completed_total_work": 192,
        "warm_round_work_count": 16,
        "calibrated_work_count": 32 if calibration else None,
        "measured_work_count": None if calibration else 32,
        "measured_duration_ns": None if calibration else 1_000_000_000,
        "measured_intervals_ns": [] if calibration else [1_000_000_000] * 3,
        "measured_interval_count": 0 if calibration else 3,
        "time_to_full_speed_ns": 100_000_000,
        "warm_end": "stable",
        "warm_stable": True,
        "warm_slowdown": {"flagged": False},
        "stop": "policy_complete",
        "over_time_budget": None,
    }
    return {
        "before": healthy_boundary(),
        "after": healthy_boundary(),
        "sample": {
            "sample_id": f"sample-{index}",
            "request_id": f"request-{index}",
            "stage": stage,
            "ordinal": ordinal,
            "duration_ns": 1_000_000_000,
            "preparation_to_ready": {"TEST_ONLY_PREPARATION": True},
            "session_time_budget": session_record,
            "environment_diagnostics": {
                "poll_count": 2,
                "mains_online_throughout": True,
                "profile_values": ["performance"],
                "profile_assessable": True,
            },
        },
    }


def _observations() -> JsonObject:
    parameters = time_budget_parameters()
    metadata: JsonObject = {
        "outcome": "scored",
        "limit_reason": None,
        "calibration": _interval_record(0, stage="calibration", ordinal=0),
        "intervals": [
            _interval_record(ordinal + 1, stage="score", ordinal=ordinal) for ordinal in range(3)
        ],
    }
    cal_record = require_object(
        require_object(require_object(metadata["calibration"], "cal")["sample"], "sample")[
            "session_time_budget"
        ],
        "session record",
    )
    cal_record["runs"] = [
        {"phase": "calibration", "work_count": 16, "duration_ns": 500_000_000},
        {"phase": "calibration", "work_count": 32, "duration_ns": 1_000_000_000},
    ]
    return synthetic_forward_raw(metadata, parameters, SOURCE_BINDING)


def test_should_use_each_full_interval_when_completed_work_is_reported() -> None:
    # Given: One calibration and three starts x three equal intervals (9 total), with fit host.
    raw = _observations()
    # When: Report derivation divides elapsed time by completed work, without subtraction.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: Preparation, missing energy and the unverified numerical scope stay explicit.
    assert report["inference_speed"] == {
        "status": "observed",
        "median_ns": "31250000",
        "minimum_ns": "31250000",
        "maximum_ns": "31250000",
    }
    assert report["interval_estimates_ns_per_forward"] == ["31250000"] * 9
    metadata = require_object(raw["forward_session"], "metadata")
    assert len(require_array(report["preparation_to_ready"], "preparation")) == 1 + len(
        require_array(metadata["intervals"], "intervals")
    )
    assert report["inference_energy"] == {
        "status": "not_measured",
        "reason": "implementation_missing",
    }
    assert report["qualification"] == "unqualified" and report["publication_eligible"] is False
    assert report["comparisons"] == [] and report["ipc_subtracted"] is False
    missing = require_object(require_array(report["load_to_ready"], "loads")[0], "load")
    assert missing == {
        "sample_id": "sample-0",
        "request_id": "request-0",
        "stage": "calibration",
        "ordinal": 0,
        "status": "not_recorded",
        "observation": None,
    }


@pytest.mark.parametrize(
    "observed,omitted,accepted",
    [
        (False, (), True),
        (False, ("load_scope", "load_to_ready"), False),
        (False, ("load_scope",), False),
        (False, ("load_to_ready",), False),
        (True, (), True),
        (True, ("load_scope", "load_to_ready"), False),
        (True, ("load_scope",), False),
        (True, ("load_to_ready",), False),
    ],
    ids=[
        "absent-explicit-missing",
        "absent-both-omitted",
        "absent-scope-only",
        "absent-loads-only",
        "observed-intact",
        "observed-both-deleted",
        "observed-scope-deleted",
        "observed-loads-deleted",
    ],
)
def test_should_preserve_exact_report_bytes_when_optional_load_projection_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    observed: bool,
    omitted: tuple[str, ...],
    accepted: bool,
) -> None:
    # Given: actual session report derivation over authored sample identities and optional anchors.
    raw = _observations()
    first = require_object(
        require_object(raw["forward_session"], "metadata")["calibration"], "calibration"
    )
    if observed:
        require_object(first["sample"], "sample")["load_to_ready"] = observe_wall(
            20, 100, SESSION_LOAD_BASIS
        )

    def derive(value: JsonObject, *, policy_root: Path) -> JsonObject:
        assert policy_root == tmp_path / "route-inputs"
        return derive_session_report(value, "TEST_ONLY", ())

    monkeypatch.setattr(measurement_replay, "derive_measurement_report", derive)
    report = derive_session_report(raw, "TEST_ONLY", ())
    for name in omitted:
        del report[name]
    (tmp_path / "report.json").write_bytes(canonical_json_bytes(report))
    # When: the real retained-report exact-byte boundary compares the stored projection.
    if accepted:
        measurement_replay._verify_derived_report(tmp_path, raw)
        report["reason"] = "TEST_ONLY_CHANGED_NONLOAD_FIELD"
        (tmp_path / "report.json").write_bytes(canonical_json_bytes(report))
        with pytest.raises(BenchmarkError, match="measurement report differs byte-for-byte"):
            measurement_replay._verify_derived_report(tmp_path, raw)
    else:
        # Then: partial fields or deletion from an observed sample cannot pass exact-byte checks.
        with pytest.raises(BenchmarkError, match="measurement report differs byte-for-byte"):
            measurement_replay._verify_derived_report(tmp_path, raw)


@pytest.mark.parametrize(
    "fault",
    ["missing_interval", "battery", "in_window_power", "lock"],
    ids=["missing-interval", "battery", "in-window-power", "lock"],
)
def test_should_preserve_failure_when_a_fresh_interval_cannot_score(fault: str) -> None:
    # Given: A full authored set before a single required condition is broken.
    raw = _observations()
    intervals = require_array(
        require_object(raw["forward_session"], "metadata")["intervals"], "intervals"
    )
    record = require_object(intervals[-1], "interval")
    if fault == "missing_interval":
        intervals.pop()
    elif fault == "battery":
        require_object(require_object(record["after"], "boundary")["host"], "host")["mains"] = {
            "status": "offline"
        }
    elif fault == "in_window_power":
        require_object(
            require_object(record["sample"], "sample")["environment_diagnostics"], "environment"
        )["mains_online_throughout"] = False
    else:
        require_object(require_object(record["after"], "boundary")["lock"], "lock")["inode"] = 2
    # When: The actual retained set is reported without replacing or trimming it.
    report = derive_session_report(raw, "TEST_ONLY", ())
    # Then: integrity/structural faults withhold speed; machine-state checks keep the time.
    expected_status = "observed" if fault in {"battery", "in_window_power"} else "not_measured"
    assert require_object(report["inference_speed"], "speed")["status"] == expected_status
    assert report["qualification"] == "unqualified"
    assert report["scored_observations"] == intervals


def test_should_separate_integrity_and_battery_speed_when_spread_exceeds_limit() -> None:
    # Given: nine over-spread intervals with either a lock integrity fault or battery power.
    lock_raw = _observations()
    lock_record = require_object(
        require_array(require_object(lock_raw["forward_session"], "metadata")["intervals"], "i")[
            -1
        ],
        "interval",
    )
    require_object(
        require_object(lock_record["sample"], "sample")["session_time_budget"], "session"
    )["measured_intervals_ns"] = [1_000_000_000, 1_000_000_000, 2_000_000_000]
    require_object(require_object(lock_record["after"], "boundary")["lock"], "lock")["inode"] = 2

    battery_raw = _observations()
    bat_record = require_object(
        require_array(require_object(battery_raw["forward_session"], "metadata")["intervals"], "i")[
            -1
        ],
        "interval",
    )
    require_object(
        require_object(bat_record["sample"], "sample")["session_time_budget"], "session"
    )["measured_intervals_ns"] = [1_000_000_000, 1_000_000_000, 2_000_000_000]
    require_object(require_object(bat_record["after"], "boundary")["host"], "host")["mains"] = {
        "status": "offline"
    }
    # When: both reports are derived.
    lock_report = derive_session_report(lock_raw, "TEST_ONLY", ())
    battery_report = derive_session_report(battery_raw, "TEST_ONLY", ())
    # Then: lock integrity failure still withholds speed; battery keeps time alongside spread.
    assert require_object(lock_report["inference_speed"], "speed")["status"] == "not_measured"
    assert "precision_not_satisfied" in str(lock_report["reason"])
    assert "fitness_lock_identity_changed" in str(lock_report["reason"])
    assert require_object(battery_report["inference_speed"], "speed")["status"] == "observed"
    assert "precision_not_satisfied" in str(battery_report["reason"])
    assert "fitness_battery" in str(battery_report["reason"])


def test_should_call_the_session_unfit_and_name_the_check_when_the_plan_records_a_change() -> None:
    # Given: a healthy synthetic session, and the same plan parameters with one fitness check
    # recorded as changed (the record that `prepare-session-plan --fitness-check` stores).
    raw = _observations()
    recorded = copy.deepcopy(require_object(raw["measurement_parameters"], "parameters"))
    require_object(recorded["fitness"], "fitness")["fitness_overrides"] = {
        "load_average_1m_max": {"default": "1.5", "value": "3"}
    }
    plain = require_object(raw["measurement_parameters"], "parameters")

    # When: the interval fitness is joined for both.
    _plain_rows, plain_failures, plain_fit = interval_fitness(raw, plain)
    _changed_rows, changed_failures, changed_fit = interval_fitness(raw, recorded)

    # Then: the unchanged plan is fit with no failure; the changed one is not fit, though every
    # observation is healthy, and names the changed check.
    assert (plain_fit, plain_failures) == (True, [])
    assert changed_fit is False
    assert changed_failures == ["fitness_check_changed_load_average_1m_max"]


@pytest.mark.parametrize(
    "setting,expected",
    [(None, True), (True, True), (False, False)],
    ids=["default-energy-policy", "energy-required", "energy-not-required"],
)
def test_should_preserve_bound_energy_policy_when_bound_results_replay(
    tmp_path: Path,
    setting: bool | None,
    expected: bool,
) -> None:
    # Given: An independently bound policy; an absent field uses the default dependency.
    partial: JsonObject = {} if setting is None else {"speed_requires_energy": setting}
    payload = canonical_json_bytes(
        {"normative_value": {"benchmark_measurement_states": {"partial_implementation": partial}}}
    )
    path = tmp_path / "spec/decisions/MEAS-001.json"
    path.parent.mkdir(parents=True)
    path.write_bytes(payload)
    raw: JsonObject = {
        "decision_digests": {"MEAS-001": sha256_bytes(payload)},
        "memory_run": {"status": "succeeded"},
    }
    # When: The dependency comes from authenticated retained bytes, not current global policy.
    required = energy_required_for_speed(raw, tmp_path)
    # Then: Only the energy reason changes; failed or absent memory still refuses independently.
    assert required is expected
    assert observer_qualification_failures(raw, energy_required=required) == (
        ["energy_observer_implementation_missing"] if expected else []
    )
    require_object(raw["memory_run"], "memory")["status"] = "failed"
    assert "untimed_memory_run_failed" in observer_qualification_failures(
        raw, energy_required=required
    )
    raw.pop("memory_run")
    assert observer_qualification_failures(raw, energy_required=required) == [
        "records_only_diagnostic_observers_implementation_missing"
    ]
    path.write_bytes(payload + b" ")
    with pytest.raises(BenchmarkError, match="MEAS-001 differs"):
        energy_required_for_speed(raw, tmp_path)
