"""Unit and refusal tests for train_session FINISH growth reporting and target detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import cast

import pytest
from benchmark_measurement_support import healthy_boundary
from kamerton_benchmark.adaptive.adaptive_budget import retained_usage
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    canonical_json_bytes,
)
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session.collection import TrainSessionCollector
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import (
    assess_train_repeatability,
    check_finish_growth,
    train_point_outcome,
    warm_stop,
)
from kamerton_benchmark.train_session.session import is_gpu_execution

from train_session.test_train_session_policy import _slow_budget_context, valid_train_parameters

_SHA = "a" * 64
_START_COUNT = 3
_INTERVAL_COUNT = 9
_REF_FINISH_NS = 1_000_000_000
_EXACT_EXCESS_NS = 200_000_000
_NEGATIVE_EXCESS_NS = -50_000_000


def _finish_ref(duration_ns: int, *, work: int = 1) -> JsonObject:
    return {
        "sample": {
            "session_time_budget": {
                "completed_total_work": work,
                "finish_duration_ns": duration_ns,
            }
        }
    }


def test_should_report_finish_growth_ratio_and_skip_when_single_step() -> None:
    # Given: one short-session reference at 1.0s FINISH and 10.0s median scored measured RUN
    frozen_multi: JsonObject = {"W": 4, "R_warm": 3, "N": 16, "L": 28}
    ref_1s = _finish_ref(1_000_000_000)
    at_two_pct: list[JsonObject] = [
        {"finish_duration_ns": 1_200_000_000, "measured_duration_ns": 10_000_000_000}
        for _ in range(_START_COUNT)
    ]
    over_two_pct: list[JsonObject] = [
        {"finish_duration_ns": 1_200_000_001, "measured_duration_ns": 10_000_000_000}
        for _ in range(_START_COUNT)
    ]
    deferred_900ms: list[JsonObject] = [
        {"finish_duration_ns": 1_900_000_000, "measured_duration_ns": 10_000_000_000}
        for _ in range(_START_COUNT)
    ]
    one_slow_outlier: list[JsonObject] = [
        {
            "finish_duration_ns": 2_500_000_000 if idx == 0 else 1_000_000_000,
            "measured_duration_ns": 10_000_000_000,
        }
        for idx in range(_START_COUNT)
    ]
    faster_scored: list[JsonObject] = [
        {"finish_duration_ns": 950_000_000, "measured_duration_ns": 10_000_000_000}
        for _ in range(_START_COUNT)
    ]

    # When: computing finish growth for 2%, +1ns over 2%, 0.9s deferral, outlier, negative, and N==1
    two_pct_check = check_finish_growth(frozen_multi, ref_1s, at_two_pct)
    over_check = check_finish_growth(frozen_multi, ref_1s, over_two_pct)
    defer_check = check_finish_growth(frozen_multi, ref_1s, deferred_900ms)
    outlier_check = check_finish_growth(frozen_multi, ref_1s, one_slow_outlier)
    negative_check = check_finish_growth(frozen_multi, ref_1s, faster_scored)
    frozen_one: JsonObject = {"W": 1, "R_warm": 1, "N": 1, "L": 8}
    single_check = check_finish_growth(frozen_one, None, deferred_900ms)

    # Then: (min(scored FINISH) - ref FINISH) / median(scored RUN) reports without a threshold flag
    for observed in (two_pct_check, over_check, defer_check, outlier_check, negative_check):
        assert observed["status"] == "observed"
        assert "growth_flagged" not in observed
        assert "maximum_ratio" not in observed
    assert two_pct_check["excess_ns"] == _EXACT_EXCESS_NS
    assert two_pct_check["finish_growth_ratio"] == "0.02"
    assert over_check["finish_growth_ratio"] == "0.0200000001"
    assert defer_check["finish_growth_ratio"] == "0.09"
    assert outlier_check["scored_finish_minimum_ns"] == _REF_FINISH_NS
    assert outlier_check["finish_growth_ratio"] == "0"
    assert negative_check["excess_ns"] == _NEGATIVE_EXCESS_NS
    assert negative_check["finish_growth_ratio"] == "-0.005"
    assert single_check["status"] == "not_applicable_single_step"
    assert "growth_flagged" not in single_check
    assert "maximum_ratio" not in single_check
    assert single_check["finish_growth_ratio"] is None


def test_should_refuse_invalid_finish_reference_when_counts_or_gpu_fields_are_missing() -> None:
    # Given: N=16 with missing finish_reference or tampered ref_work == N
    frozen_multi: JsonObject = {"W": 4, "R_warm": 3, "N": 16, "L": 28}
    scored_recs: list[JsonObject] = [
        {
            "completed_total_work": 60,
            "finish_duration_ns": 5_000_000,
            "measured_work_count": 16,
            "measured_duration_ns": 10_000_000_000,
            "measured_intervals_ns": [10_000_000_000, 10_000_000_000, 10_000_000_000],
            "measured_interval_count": 3,
            "final_state_digest": _SHA,
            "over_time_budget": None,
            "warm_stable": True,
        }
        for _ in range(_START_COUNT)
    ]
    meta: JsonObject = {
        "calibration": {
            "sample": {"session_time_budget": {"warm_end": "stable", "over_time_budget": None}}
        },
        "frozen": frozen_multi,
        "limit_reason": None,
        "intervals": [{"sample": {"session_time_budget": rec}} for rec in scored_recs],
    }

    # When: checking finish growth without the reference session and inspecting execution targets
    missing_fg = check_finish_growth(frozen_multi, None, scored_recs)
    rep = assess_train_repeatability(scored_recs, declared_repeatable=True)
    outcome = train_point_outcome(meta, missing_fg, rep, _INTERVAL_COUNT)

    # Then: missing finish_reference disqualifies N > 1 and invalid refs/targets fail closed
    assert missing_fg["status"] == "not_assessed"
    assert outcome == "scored_unqualified"

    tampered_ref = _finish_ref(5_000_000, work=16)
    with pytest.raises(BenchmarkError) as err_ref:
        check_finish_growth(frozen_multi, tampered_ref, scored_recs)
    assert err_ref.value.code == "BENCH_SESSION_REPLAY"
    assert "strictly less than N" in str(err_ref.value)

    assert is_gpu_execution({"target_id": "cpu", "device_id": "host_cpu"}) is False
    assert is_gpu_execution({"target_id": "gpu", "device_id": "gpu0"}) is True
    for bad_exec, expected_code in (
        ({}, "BENCH_EXECUTION_TARGET"),
        ({"target_id": "cpu"}, "BENCH_EXECUTION_TARGET"),
        ({"device_id": "host_cpu"}, "BENCH_EXECUTION_TARGET"),
        ({"target_id": "", "device_id": "host_cpu"}, "BENCH_SCHEMA_TYPE"),
    ):
        with pytest.raises(BenchmarkError) as err_exec:
            is_gpu_execution(cast(JsonObject, bad_exec))
        assert err_exec.value.code == expected_code


@pytest.mark.parametrize(
    "plan,expects_gpu",
    (("julia-cpu", False), ("julia-reactant-cpu", False), ("julia-gpu", True)),
    ids=("blas-uses-host-memory", "reactant-cpu-uses-host-memory", "rocm-uses-device-memory"),
)
def test_should_select_training_memory_pool_when_julia_targets_native(
    plan: str, expects_gpu: bool
) -> None:
    # Given: the actual forward plan that declares this native Julia execution.
    path = Path(__file__).resolve().parents[4] / f"benchmarks/plans/{plan}-forward-session.json"
    execution = json.loads(path.read_bytes())["requested_execution"]
    # When: training classifies the hardware for its memory samples.
    observed = is_gpu_execution(execution)
    # Then: only ROCm uses device memory; neither CPU route does.
    assert observed is expects_gpu


def test_should_check_warm_stability_before_maximum_when_scoring_warm_rounds() -> None:
    # Given: warm rounds reaching warm_maximum_ns (30s) with stable vs unstable rounds at min rounds
    budget = TrainTimeBudget.from_parameters(valid_train_parameters(cycle_length=4))
    stable_at_max = [10_000_000_000, 10_000_000_000, 10_000_000_000]
    unstable_at_max = [
        5_000_000_000,
        5_000_000_000,
        5_000_000_000,
        4_000_000_000,
        5_000_000_000,
        6_000_000_000,
    ]

    # When: checking warm_stop at exact warm_maximum_ns and scoring with one unstable warm session
    assert warm_stop(stable_at_max, budget.warm_maximum_ns, budget) == "stable"
    assert warm_stop(unstable_at_max, budget.warm_maximum_ns, budget) == "not_stable_at_maximum"
    frozen: JsonObject = {"W": 1, "R_warm": 6, "N": 1, "L": 9}
    scored_recs: list[JsonObject] = [
        {
            "completed_total_work": 9,
            "final_state_digest": _SHA,
            "measured_work_count": 1,
            "measured_duration_ns": 10_000_000_000,
            "measured_intervals_ns": [10_000_000_000, 10_000_000_000, 10_000_000_000],
            "measured_interval_count": 3,
            "finish_duration_ns": 5_000_000,
            "over_time_budget": None,
            "warm_stable": idx != 0,
        }
        for idx in range(_START_COUNT)
    ]
    meta: JsonObject = {
        "calibration": {
            "sample": {"session_time_budget": {"warm_end": "stable", "over_time_budget": None}}
        },
        "frozen": frozen,
        "limit_reason": None,
        "intervals": [{"sample": {"session_time_budget": rec}} for rec in scored_recs],
    }
    fg = check_finish_growth(frozen, None, scored_recs)
    rep = assess_train_repeatability(scored_recs, declared_repeatable=True)

    # Then: stability at maximum counts as stable, and any unstable scored session disqualifies
    assert train_point_outcome(meta, fg, rep, _INTERVAL_COUNT) == "scored_unqualified"


def test_should_exempt_leased_training_states_when_computing_active_cycle_reserve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a records_only training bundle with leased initial states and K=1536 cyclic pairs
    cycle_k = 1536
    params = valid_train_parameters(cycle_length=cycle_k)
    store = FileStore(tmp_path / "state")
    try:
        bundle = store.create_directory(Path("leased-train"))
        prep_out = store.create_directory(Path("leased-train/preparation/outputs"))
        sample_in = store.create_directory(Path("leased-train/samples/s0/inputs"))
        leased_specs = (
            ("initial_parameters", "parameters", 2048),
            ("initial_optimizer_state_tensorpack", "optimizer_state_tensorpack", 2048),
            ("initial_optimizer_state", "optimizer_state", 512),
            ("initial_neuron_reset_ledger", "neuron_reset_ledger", 256),
            ("initialization_record", "initialization_record", 128),
        )
        outputs: list[JsonValue] = []
        for original, role, size in leased_specs:
            (sample_in / role).write_bytes(b"x" * size)
            outputs.append(
                {"name": original, "path": f"outputs/{original}", "byte_count": str(size)}
            )
        (prep_out / "report.json").write_bytes(canonical_json_bytes({"outputs": outputs}))

        # When: measuring retained_usage during active session and checking collector reserve
        usage = retained_usage(bundle, params, active_forward_sample=sample_in.parent)
        ctx = _slow_budget_context(store, bundle, params)
        monkeypatch.setattr(
            "kamerton_benchmark.train_session.collection.authenticated_route_repeatability",
            lambda *_args: True,
        )
        collector = TrainSessionCollector(
            ctx, {}, lambda *_args: {}, lambda _e, _b, _l: healthy_boundary()
        )
        reserve = collector._reserve(_START_COUNT + 1)

        # Then: all 5 leased training states are excluded (only report.json remains)
        expected_evidence_file_limit = 4096
        assert usage["file_count"] == 1
        assert usage["byte_count"] == (prep_out / "report.json").stat().st_size
        assert int(str(reserve["file_count"])) < 2 * cycle_k
        assert int(str(reserve["file_count"])) + 2 * cycle_k + 400 < expected_evidence_file_limit

        # And: tampering a leased training state size fails closed
        (sample_in / "parameters").write_bytes(b"x" * 10)
        with pytest.raises(BenchmarkError) as err_tamper:
            retained_usage(bundle, params, active_forward_sample=sample_in.parent)
        assert err_tamper.value.code == "BENCH_TRAIN_ARTIFACT"
    finally:
        store.close()
