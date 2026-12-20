"""End-to-end fake-engine verification of the multi-start benchmark method and projection."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine.interval_telemetry import summarize_environment_telemetry
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_NOT_STEADY,
    LABEL_PARTIAL,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
)
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_NOT_STEADY,
    classify_retry_trigger,
)
from kamerton_benchmark.results.report import IDENTITY_FIELDS
from kamerton_benchmark.statistics import median_decimal
from kamerton_benchmark.time_budget.duration_schedule import (
    StartIntervalSchedule,
    StartObservation,
    summarize_start_intervals,
)
from kamerton_benchmark.time_budget.measurement_selection import train_session_parameters
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionLimits,
    TrainSessionPlan,
    assess_train_repeatability,
    check_finish_growth,
    train_point_outcome,
    train_policy_step,
    warm_stop,
)
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report
from kamerton_quality.coverage_execution.coverage_environment_hosts import (
    selected_test_executable,
    stage_test_git_executable,
)
from kamerton_quality.docs_site.results import ResultsPin, read_preview_results
from meas_policy_test_support import synthetic_meas_normative
from publication.test_public_result_bundle_export import ROOT

from train_session.test_train_session_end_to_end import (
    _fast_train_parameters,
    _run_collector_point,
)
from train_session.test_train_session_report import (
    _synthetic_interval,
    _synthetic_raw_point,
    _synthetic_session_start,
)
from train_session.train_session_projection_support import (
    export_training_bundle_row,
    install_deterministic_session_clock,
    stabilize_collected_env,
)

_stabilize_collected_env = stabilize_collected_env

_REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"
_EXPECTED_STARTS = 3
_EXPECTED_INTERVALS = 9
_MIN_WARM_ROUNDS = 6


def _git(checkout: Path, *arguments: str) -> str:
    return subprocess.run(
        [selected_test_executable(ROOT, "git"), *arguments],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _project_single_row_markdown(tmp_path: Path, row: JsonObject) -> tuple[str, dict[str, object]]:
    checkout = tmp_path / "results-checkout"
    checkout.mkdir()
    _git(checkout, "init", "--object-format=sha1", "-q")
    _git(checkout, "config", "user.name", "Method Test")
    _git(checkout, "config", "user.email", "method-test@example.invalid")
    results_dir = checkout / "results"
    results_dir.mkdir()
    live_version = (ROOT / "VERSION").read_text(encoding="ascii").strip()
    assert row["kamerton_version"] == live_version
    v010_row: JsonObject = {**row, "kamerton_version": "0.1.0"}
    payload = canonical_json_bytes(v010_row)
    (results_dir / f"{hashlib.sha256(payload).hexdigest()}.json").write_bytes(payload)
    _git(checkout, "add", "results")
    _git(checkout, "commit", "-q", "-m", "Add synthetic method row")
    pin = ResultsPin(checkout, _git(checkout, "rev-parse", "HEAD"))
    v010_root = tmp_path / "v010-root"
    v010_root.mkdir()
    (v010_root / "VERSION").write_text("0.1.0\n", encoding="ascii")
    for folder in ("benchmarks", "spec"):
        shutil.copytree(ROOT / folder, v010_root / folder)
    git_executable = Path(selected_test_executable(ROOT, "git")).resolve(strict=True)
    stage_test_git_executable(v010_root, {"PATH": str(git_executable.parent)})
    projected = read_preview_results(v010_root, pin)
    preview_row = next(item for item in projected.rows if item.status == "preview")
    return projected.markdown(), preview_row.record(pin.revision)


def _assert_all_starts_isolated(bundle: Path, metadata: JsonObject) -> None:
    entries = [
        require_object(metadata["calibration"], "cal"),
        *(
            require_object(item, "start")
            for item in require_array(metadata["intervals"], "intervals")
        ),
    ]
    for entry in entries:
        sample_id = str(require_object(entry["sample"], "sample")["sample_id"])
        trace = load_json(
            bundle / "samples" / sample_id / "session-trace.json", "session trace", canonical=True
        )
        ex0 = require_object(require_array(trace["exchanges"], "exchanges")[0], "exchange 0")
        isolation = require_object(ex0["compile_cache_isolation"], "compile_cache_isolation")
        assert isolation["isolated"] is True and isolation["verified_at_launch"] is True
        assert "TRITON_CACHE_DIR" in require_array(isolation["variables"], "variables")


def test_should_execute_3x3_fake_worker_through_replay_report_and_results_page_when_steady(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a live supervised fake training worker configured with a 3x3 start schedule.
    install_deterministic_session_clock(tmp_path, monkeypatch, step_ns=10_000_000)
    params = _fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 10_000_000
    budget["warm_minimum_ns"] = 20_000_000
    budget["warm_maximum_ns"] = 250_000_000
    budget["target_duration_ns"] = 40_000_000
    # When: running collection, replay, report derivation, public export, and Markdown rendering.
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=0.010, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    stabilize_collected_env(metadata)
    _assert_all_starts_isolated(bundle, metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    summary = require_object(report["start_schedule_summary"], "start_schedule_summary")
    starts = [require_object(item, "start") for item in require_array(summary["starts"], "starts")]
    telemetry = require_object(report["interval_telemetry"], "interval_telemetry")
    row = export_training_bundle_row(monkeypatch, bundle, raw, report)
    page, row_record = _project_single_row_markdown(tmp_path, row)
    # Then: isolated caches, 9 intervals, per-start records, range, and rendered page all align.
    assert len(starts) == _EXPECTED_STARTS
    assert summary["completed_intervals"] == _EXPECTED_INTERVALS
    for entry in starts:
        assert len(require_array(entry["interval_durations_ns"], "durs")) == _EXPECTED_STARTS
        assert entry["load_to_ready_ns"] is not None
        assert entry["warm_rounds_ns"]
        assert entry["median_ns"] is not None
    assert require_object(telemetry["gpu_clock"], "clock")["status"] in {"observed", "unavailable"}
    assert require_object(telemetry["package_power"], "power")["status"] in {
        "observed",
        "unavailable",
    }
    assert row["outcome"] == "preview"
    assert "9 intervals, spread" in page
    assert "(range " in page and "start medians:" in page
    assert "Final training state matched across 3 repeats." in page
    labels = list(require_array(require_object(row["measurements"], "m").get("labels", []), "l"))
    assert "warmup_did_not_settle" not in labels
    for raw_interval in require_array(metadata["intervals"], "intervals"):
        rec = require_object(
            require_object(require_object(raw_interval, "i")["sample"], "s")["session_time_budget"],
            "rec",
        )
        assert rec["warm_end"] == "replayed_calibration_count"
    assert row_record["ranked_eligible"] is (not labels)


def test_should_export_unlabeled_and_rank_when_finish_growth_exceeds_policy_ratio(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a live 3x3 fake training run whose FINISH grows proportionally with completed steps
    # so finish_growth_ratio is well above 0.02 while timed step intervals stay completely steady.
    install_deterministic_session_clock(
        tmp_path, monkeypatch, step_ns=10_000_000, finish_ns_per_step=1_000_000
    )
    params = _fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 10_000_000
    budget["warm_minimum_ns"] = 20_000_000
    budget["warm_maximum_ns"] = 250_000_000
    budget["target_duration_ns"] = 40_000_000

    # When: collecting, replaying, deriving the report, strictly exporting, and ranking the row.
    bundle, raw = _run_collector_point(tmp_path, step_delay_s=0.001, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    finish_check = require_object(metadata["finish_growth_check"], "finish_growth_check")
    stabilize_collected_env(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    row = export_training_bundle_row(monkeypatch, bundle, raw, report)
    page, row_record = _project_single_row_markdown(tmp_path, row)
    measurements = require_object(row["measurements"], "measurements")

    # Then: finish growth above 0.02 is reported but the point exports with its time, unlabeled,
    # and ranked.
    assert finish_check["status"] == "observed"
    assert "growth_flagged" not in finish_check
    assert "maximum_ratio" not in finish_check
    assert Decimal(str(finish_check["finish_growth_ratio"])) > Decimal("0.02")
    assert metadata["outcome"] == "scored"
    assert "finish_duration_grew_with_step_count" not in str(report["reason"])
    assert row["outcome"] == "preview"
    assert measurements["median"] == "10000000"
    assert "labels" not in measurements
    assert "check_note" not in measurements
    assert row_record["status"] == "preview"
    assert row_record["labels"] == []
    assert row_record["ranked_eligible"] is True
    assert row_record["rank"] == 1
    assert "10.0 ms per training step" in page
    assert "(unranked)" not in page


def test_should_distinguish_exact_ten_percent_spread_from_unsteady_and_trigger_retry_when_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: two complete 3x3 points with unrounded spreads of exactly 0.10 and 0.1001.
    cal = _synthetic_interval("calibration", 0, 10_000_000_000, 1)
    exact_durs = (
        (9_500_000_000, 10_000_000_000, 10_000_000_000),
        (10_000_000_000, 10_000_000_000, 10_000_000_000),
        (10_000_000_000, 10_000_000_000, 10_500_000_000),
    )
    over_durs = (
        (9_500_000_000, 10_000_000_000, 10_000_000_000),
        (10_000_000_000, 10_000_000_000, 10_000_000_000),
        (10_000_000_000, 10_000_000_000, 10_501_000_000),
    )

    def _build_report(groups: tuple[tuple[int, ...], ...]) -> tuple[JsonObject, JsonObject]:
        ivs: list[JsonValue] = []
        for idx, grp in enumerate(groups):
            iv = _synthetic_interval("score", idx, grp[0], 1)
            rec = require_object(require_object(iv["sample"], "s")["session_time_budget"], "rec")
            rec["measured_intervals_ns"] = list(grp)
            rec["measured_interval_count"] = len(grp)
            ivs.append(iv)
        raw = _synthetic_raw_point(cal, ivs, {"W": 1, "R_warm": 6, "N": 1, "L": 9})
        ts = require_object(raw["train_session"], "ts")
        recs = [
            require_object(
                require_object(require_object(item, "i")["sample"], "s")["session_time_budget"],
                "rec",
            )
            for item in ivs
        ]
        ts["outcome"] = train_point_outcome(
            ts,
            require_object(ts["finish_growth_check"], "fg"),
            require_object(ts["repeatability_observation"], "rep"),
            _EXPECTED_INTERVALS,
        )
        assert len(recs) == _EXPECTED_STARTS
        return raw, derive_train_session_report(raw, _REPORT_SCHEMA, IDENTITY_FIELDS)

    # When: deriving reports and projecting the unsteady point to a public row.
    _raw_exact, rep_exact = _build_report(exact_durs)
    raw_over, rep_over = _build_report(over_durs)
    assert require_object(rep_exact["precision"], "p")["satisfies_precision_rule"] is True
    assert classify_retry_trigger(rep_exact) is None
    assert require_object(rep_over["precision"], "p")["satisfies_precision_rule"] is False
    assert classify_retry_trigger(rep_over) == RETRY_TRIGGER_NOT_STEADY
    bundle = tmp_path / "over-bundle"
    row = export_training_bundle_row(monkeypatch, bundle, raw_over, rep_over)
    page, row_record = _project_single_row_markdown(tmp_path, row)
    # Then: exact 10.0% passes cleanly, while 10.01% keeps its time with the not steady label.
    assert require_object(row["measurements"], "m")["labels"] == [LABEL_NOT_STEADY]
    assert "not steady (unranked)" in page and "10.01%" in page
    assert row_record["ranked_eligible"] is False


def test_should_keep_ninth_crossing_complete_and_mark_seventh_crossing_partial_when_capped() -> (
    None
):
    # Given: a 3x3 training budget of 900s where each interval takes 140s (7th crosses 900s) vs
    # 105s (9th crosses 900s at 945s, completing cleanly as 9/9).
    params = _fast_train_parameters()
    require_object(params["session_time_budget"], "stb")["scored_run_budget_seconds"] = 900
    budget = TrainTimeBudget.from_parameters(params)
    plan = TrainSessionPlan(
        stage="score",
        budget=budget,
        round_work=1,
        warm_round_count=1,
        measured_work=1,
        measured_intervals=3,
    )
    warm_prefix = [TrainExchange("warm", 1, 140_000_000_000)]
    # When: checking whether interval 8 starts after 6 prior intervals (840s) + 7th (140s = 980s).
    step_seven = train_policy_step(
        plan, warm_prefix, TrainSessionLimits(allowance=10, prior_scored_run_ns=840_000_000_000)
    )
    step_eight = train_policy_step(
        plan,
        [*warm_prefix, TrainExchange("measured", 1, 140_000_000_000)],
        TrainSessionLimits(allowance=10, prior_scored_run_ns=840_000_000_000),
    )
    # And checking when the 9th interval itself crosses 900s (8 * 105s = 840s < 900s; 9th = 945s).
    step_nine = train_policy_step(
        plan,
        [
            *warm_prefix,
            TrainExchange("measured", 1, 105_000_000_000),
            TrainExchange("measured", 1, 105_000_000_000),
        ],
        TrainSessionLimits(allowance=10, prior_scored_run_ns=630_000_000_000),
    )
    after_nine = train_policy_step(
        plan,
        [
            *warm_prefix,
            TrainExchange("measured", 1, 105_000_000_000),
            TrainExchange("measured", 1, 105_000_000_000),
            TrainExchange("measured", 1, 105_000_000_000),
        ],
        TrainSessionLimits(allowance=10, prior_scored_run_ns=630_000_000_000),
    )
    # Then: 7th runs and 8th stops as scored_run_budget_seconds; 9th runs and ends policy_complete.
    assert step_seven == ("measured", 1)
    assert step_eight == "scored_run_budget_seconds"
    assert step_nine == ("measured", 1)
    assert after_nine == "policy_complete"


def test_should_apply_min_warm_rounds_and_time_cap_when_warmups_are_slow() -> None:
    # Given: a budget with warm_maximum_ns=30s, min_warm_rounds=6, warm_time_cap_seconds=600.
    params = _fast_train_parameters()
    stb = require_object(params["session_time_budget"], "stb")
    stb["warm_minimum_ns"] = 2_000_000_000
    stb["warm_maximum_ns"] = 30_000_000_000
    stb["min_warm_rounds"] = _MIN_WARM_ROUNDS
    stb["warm_time_cap_seconds"] = 600
    budget = TrainTimeBudget.from_parameters(params)
    # When: 5 rounds exceed 30s without settling, then round 6 settles; vs slow rounds hitting 600s.
    five_unsettled = [
        80_000_000_000,
        65_000_000_000,
        60_000_000_000,
        50_000_000_000,
        62_000_000_000,
    ]
    six_settled = [
        80_000_000_000,
        65_000_000_000,
        60_000_000_000,
        61_000_000_000,
        60_000_000_000,
        61_000_000_000,
    ]
    capped_rounds = [250_000_000_000, 200_000_000_000, 170_000_000_000]
    # Then: warm_maximum_ns waits for 6 rounds, warm_time_cap stops slow starts, and never retries.
    assert warm_stop(five_unsettled, sum(five_unsettled), budget) is None
    assert warm_stop(six_settled, sum(six_settled), budget) == "stable"
    assert warm_stop(capped_rounds, sum(capped_rounds), budget) == "warm_time_cap"
    capped_report: JsonObject = {
        "reason": "training_numerics_not_verified; scored_unqualified; warmup_cut_by_time_cap",
        "precision": {"satisfies_precision_rule": True, "all_estimates_positive": True},
    }
    assert classify_retry_trigger(capped_report) is None
    assert LABEL_WARMUP_CUT_BY_TIME_CAP == "warmup_cut_by_time_cap"
    assert LABEL_PARTIAL == "partial"


def test_should_compute_even_count_median_and_equal_start_weight_when_point_is_partial() -> None:
    # Given: a partial 2-start point (start 0 has 3 intervals at 100ns, start 1 has 1 at 200ns).
    schedule = StartIntervalSchedule(
        starts_per_point=_EXPECTED_STARTS,
        interval_schedule=(3, 3, 3),
        interval_count=_EXPECTED_INTERVALS,
    )
    observations = [
        StartObservation(
            start_ordinal=0,
            measured_work_count=1,
            interval_durations_ns=(100, 100, 100),
            interval_estimates_ns=(Decimal(100), Decimal(100), Decimal(100)),
            load_to_ready_ns=500,
            warm_rounds_ns=(100, 100, 100),
            warm_end="stable",
            warm_stable=True,
        ),
        StartObservation(
            start_ordinal=1,
            measured_work_count=1,
            interval_durations_ns=(200,),
            interval_estimates_ns=(Decimal(200),),
            load_to_ready_ns=500,
            warm_rounds_ns=(200, 200, 200),
            warm_end="stable",
            warm_stable=True,
        ),
    ]
    # When: summarizing start intervals and checking even-count median values.
    summary = summarize_start_intervals(schedule, observations)
    # Then: equal-start weighting averages the 2 start medians (150), not pooled (100).
    assert summary["equal_start_weighted_median_ns"] == "150"
    assert summary["all_interval_median_ns"] == "100"
    assert median_decimal([Decimal(10), Decimal(20), Decimal(30), Decimal(40)]) == Decimal(25)
    assert median_decimal([Decimal(10), Decimal(30)]) == Decimal(20)


@pytest.mark.parametrize(
    "missing_field",
    [
        pytest.param("starts_per_point", id="missing-starts-per-point"),
        pytest.param("interval_schedule", id="missing-interval-schedule"),
        pytest.param("min_warm_rounds", id="missing-min-warm-rounds"),
        pytest.param("warm_time_cap_seconds", id="missing-warm-time-cap"),
        pytest.param("scored_run_budget_seconds", id="missing-scored-run-budget"),
        pytest.param("load_compile_budget_seconds", id="missing-load-compile-budget"),
    ],
)
def test_should_refuse_meas_policy_when_required_fields_missing_or_cache_policy_present(
    missing_field: str,
) -> None:
    # Given: a synthetic MEAS-001 policy missing a required field or adding compile_cache_policy.
    normative = synthetic_meas_normative()
    trn = require_object(
        normative["ordinary_train_session_completed_work"], "train session procedure"
    )
    if missing_field in {"starts_per_point", "interval_schedule"}:
        require_object(trn["selected_sampling"], "selected_sampling").pop(missing_field)
    else:
        require_object(trn["selected_time_budget"], "selected_time_budget").pop(missing_field)
    # When: resolving training parameters from the incomplete or mutated policy document.
    # Then: selection fails closed on missing fields and on forbidden compile_cache_policy.
    with pytest.raises(BenchmarkError) as missing_err:
        train_session_parameters(normative, train_cycle_length=2)
    assert missing_err.value.code in {
        "BENCH_MEAS_SELECTION",
        "BENCH_SESSION_POLICY",
        "BENCH_SCHEMA_FIELDS",
    }
    extra_normative = synthetic_meas_normative()
    extra_trn = require_object(
        extra_normative["ordinary_train_session_completed_work"], "train session procedure"
    )
    require_object(extra_trn["selected_time_budget"], "selected_time_budget")[
        "compile_cache_policy"
    ] = "reuse_within_point"
    with pytest.raises(BenchmarkError) as extra_err:
        train_session_parameters(extra_normative, train_cycle_length=2)
    assert extra_err.value.code in {
        "BENCH_MEAS_SELECTION",
        "BENCH_SESSION_POLICY",
        "BENCH_SCHEMA_FIELDS",
    }


def test_should_summarize_interval_telemetry_when_sensors_vary() -> None:
    # Given: recorded sensor diagnostics and absent sensor diagnostics.
    recorded_env: JsonObject = {
        "sensors": [
            {
                "source": "/sys/class/drm/card1/device/pp_dpm_sclk",
                "values": ["0: 2050Mhz", "1: 2100Mhz *", "2: 2150Mhz"],
            },
            {
                "source": "/sys/class/drm/card1/device/hwmon/hwmon4/power1_average",
                "values": [52_000_000, 54_000_000, 56_000_000],
            },
        ]
    }
    unavailable_env: JsonObject = {"sensors": []}
    # When: summarizing recorded vs unavailable interval telemetry.
    recorded = summarize_environment_telemetry([recorded_env])
    unavailable = summarize_environment_telemetry([unavailable_env])
    # Then: sensors report units/coverage and absent sensors stay unavailable.
    clock = require_object(recorded["gpu_clock"], "clock")
    power = require_object(recorded["package_power"], "power")
    assert clock["status"] == "observed" and clock["units"] == "MHz"
    assert clock["median_mhz"] == "2100"
    assert power["status"] == "observed" and power["coverage"] == "processor_package_cpu_and_gpu"
    assert power["median_watts"] == "54"
    assert require_object(unavailable["gpu_clock"], "unavail clock")["status"] == "unavailable"
    assert require_object(unavailable["package_power"], "unavail power")["status"] == "unavailable"
    assert check_finish_growth(None, None, [])["status"] == "not_assessed"
    assert (
        assess_train_repeatability([], declared_repeatable=True)["comparison_status"]
        == "not_assessed"
    )
