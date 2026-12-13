"""Tests for session loop deadlines, open preemption, scored warmup caps, and zero-interval rows."""

from __future__ import annotations

import os
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.forward_session import time_budget_session as fwd_session
from kamerton_benchmark.forward_session.time_budget import SessionPlan
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_array, require_object
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    TrainingResultRequest,
    public_forward_result_row,
    public_training_result_row,
)
from kamerton_benchmark.publication.public_rows.validation import (
    DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON,
    LABEL_PARTIAL,
    LABEL_WARMUP_CUT_BY_TIME_CAP,
    LABEL_WARMUP_DID_NOT_SETTLE,
)
from kamerton_benchmark.results.point_retries import classify_retry_trigger
from kamerton_benchmark.supervision import worker as worker_mod
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.time_budget import time_budget_core
from kamerton_benchmark.time_budget.time_budget_core import (
    POINT_WALL_TIME_LIMIT_REASON,
    did_not_finish_within_budget_text,
)
from kamerton_benchmark.time_budget.time_budget_shared import SessionEvidenceRoom
from kamerton_benchmark.train_session import collection as train_collection
from kamerton_benchmark.train_session import session as train_session_mod
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import (
    TrainExchange,
    TrainSessionPlan,
    assess_train_repeatability,
)
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report
from meas_policy_test_support import TEST_POINT_WALL_TIME_LIMIT_SECONDS
from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)

from train_session import test_train_session_end_to_end as train_e2e
from train_session.test_benchmark_method_end_to_end import _stabilize_collected_env
from train_session.test_benchmark_method_guarantees import _export_real_training_row
from train_session.test_train_session_policy import valid_train_parameters
from train_session.test_train_session_report import _synthetic_session_start
from train_session.time_limits.point_wall_deadline_support import (
    BOUNDARY_ADVANCE_NS,
    BOUNDARY_LIMIT_SECONDS,
    engine_reach_and_wait_hook,
    install_controlled_deadline_clock,
)
from train_session.time_limits.test_point_wall_time_limits import (
    _NINE_INTERVALS,
    _REPORT_SCHEMA,
    _SIX_INTERVALS,
    _STEP_CAP_SECONDS,
    _THREE_INTERVALS,
    _train_params_with_limit,
)

_EXPECTED_POINT_WALL_LIMIT_SECONDS = 5400


class _FakeLoopRoom:
    def observe(self) -> None:
        pass

    def allows(self, _exchanges: int) -> bool:
        return True


class _FakeLoopSession:
    def __init__(self, now_ns: list[int], deadline_ns: int, finish_called: list[str]) -> None:
        self.ready: JsonObject = {"kind": "ready"}
        self._now_ns = now_ns
        self._deadline_ns = deadline_ns
        self._finish_called = finish_called

    def __enter__(self) -> _FakeLoopSession:
        return self

    def __exit__(self, *_exc: object) -> None:
        pass

    def empty(self) -> JsonObject:
        return {"kind": "empty"}

    def run(self, _work: int, **_kw: object) -> JsonObject:
        self._now_ns[0] = self._deadline_ns + 1
        return {"duration_ns": 100}

    def run_with_timeout_ms(self, _work: int, _ms: int, **_kw: object) -> JsonObject:
        self._now_ns[0] = self._deadline_ns + 1
        return {"duration_ns": 100}

    def finish(self, **_kw: object) -> JsonObject:
        self._finish_called.append("finish")
        return {"kind": "finish"}


def test_should_consult_policy_first_when_point_deadline_passes_after_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a fake monotonic clock that crosses point_deadline_ns right after the final RUN.
    now_ns = [1_000_000_000]
    deadline_ns = 2_000_000_000
    monkeypatch.setattr(time, "perf_counter_ns", lambda: now_ns[0])
    finish_called: list[str] = []
    worker = SimpleNamespace(
        ordinary_session=lambda _decl: _FakeLoopSession(now_ns, deadline_ns, finish_called)
    )
    ctx = cast(
        MeasurementContext,
        SimpleNamespace(
            worker=worker, deadline_ns=deadline_ns, cell=SimpleNamespace(timeout_seconds=60)
        ),
    )
    decl = cast(SessionDeclaration, SimpleNamespace(answer_wait_limit_seconds=60))
    room = cast(SessionEvidenceRoom, _FakeLoopRoom())
    fwd_stops: list[object] = []
    trn_stops: list[object] = []

    def record_policy(log: list[object], history: list[object]) -> object:
        step: object = ("measured", 1) if not history else "policy_complete"
        log.append(step)
        return step

    monkeypatch.setattr(
        fwd_session, "policy_step", lambda _plan, history, _lim: record_policy(fwd_stops, history)
    )
    monkeypatch.setattr(
        train_session_mod,
        "train_policy_step",
        lambda _plan, history, _lim: record_policy(trn_stops, history),
    )
    fwd_plan = cast(SessionPlan, SimpleNamespace(stage="score", measured_work=1))
    trn_plan = TrainSessionPlan(
        "score", TrainTimeBudget.from_parameters(valid_train_parameters()), 1, 1, 1
    )
    # When: running both session loops across the post-RUN deadline transition.
    with pytest.raises(BenchmarkError) as fwd_err:
        fwd_session._execute_forward_session(
            ctx, decl, fwd_plan, room, fwd_session.SessionLimits(10, 0)
        )
    now_ns[0] = 1_000_000_000
    trn_cfg = train_session_mod._SessionRunConfig(
        {"session_work_limit": 10, "prior_scored_run_ns": 0}, False, Path("sample")
    )
    with pytest.raises(BenchmarkError) as trn_err:
        train_session_mod._execute_session_loop(ctx, decl, trn_plan, room, trn_cfg)
    # Then: both loops consult policy FIRST ("policy_complete") and block FINISH past deadline.
    assert fwd_stops == [("measured", 1), "policy_complete"]
    assert trn_stops == [("measured", 1), "policy_complete"]
    assert fwd_err.value.code == "BENCH_POINT_WALL_LIMIT"
    assert trn_err.value.code == "BENCH_POINT_WALL_LIMIT"
    assert finish_called == []


def _open_request(session_id: str, *, include_monotonic_ns: bool = True) -> JsonObject:
    req: JsonObject = {
        "kind": "session",
        "command": "open",
        "work_directory": "sample",
        "operation": "forward",
        "timeout_milliseconds": 1_000,
        "session_work_limit": 10,
        "session_id": session_id,
        "source_binding": {},
        "source_binding_reference": {},
        "engine_id": "dotnet_educational",
        "observe_utilization": False,
        "stream_states": False,
        "point_remaining_milliseconds": 1_000,
    }
    if include_monotonic_ns:
        req["point_deadline_monotonic_ns"] = 101_000_000_000
    return req


@pytest.mark.parametrize(
    "include_monotonic_ns", [True, False], ids=["monotonic-ns", "remaining-ms"]
)
def test_should_preserve_monotonic_deadline_when_open_preparation_elapses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_monotonic_ns: bool
) -> None:
    # Given: _start_ordinary_session stubbed with a controllable monotonic clock at 100.0 s.
    work_dir = tmp_path / "sample"
    work_dir.mkdir()
    now_s = [100.0]
    prep_advance_s = [3.0]
    spawned: list[str] = []
    captured_deadlines: list[tuple[float, float | None]] = []

    def fake_prepare_state(*_args: object) -> tuple[object, object, dict[str, str], JsonObject]:
        now_s[0] += prep_advance_s[0]
        return SimpleNamespace(), SimpleNamespace(), {}, {}

    def fake_start_engine(*_args: object, **_kw: object) -> tuple[object, None, int]:
        spawned.append("launched")
        return SimpleNamespace(pid=12345), None, int(now_s[0] * 1_000_000_000)

    def fake_active(
        _resources: object, _state: object, deadline: float, *, point_deadline: float | None = None
    ) -> object:
        captured_deadlines.append((deadline, point_deadline))
        return SimpleNamespace(deadline=deadline, point_deadline=point_deadline)

    monkeypatch.setattr(time, "monotonic", lambda: now_s[0])
    monkeypatch.setattr(worker_mod, "_prepare_session_state", fake_prepare_state)
    monkeypatch.setattr(worker_mod, "authenticated_shell_launch", lambda *_a: nullcontext(None))
    monkeypatch.setattr(worker_mod, "has_exclusive_gpu_lease", lambda: False)
    monkeypatch.setattr(worker_mod, "_start_engine_process", fake_start_engine)
    monkeypatch.setattr(worker_mod, "ActiveSession", fake_active)

    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    # When: opening sessions where preparation first exceeds and then stays within the deadline.
    try:
        with pytest.raises(BenchmarkError) as err_expired:
            worker_mod._start_ordinary_session(
                0,
                bundle_fd,
                _open_request("sess-1", include_monotonic_ns=include_monotonic_ns),
                "a" * 64,
            )
        assert err_expired.value.code == "BENCH_POINT_WALL_LIMIT"
        assert spawned == []

        now_s[0] = 100.25 if include_monotonic_ns else 100.0
        prep_advance_s[0] = 0.25 if include_monotonic_ns else 0.5
        worker_mod._start_ordinary_session(
            0,
            bundle_fd,
            _open_request("sess-1", include_monotonic_ns=include_monotonic_ns),
            "a" * 64,
        )
    finally:
        os.close(bundle_fd)
    # Then: expired prep blocks spawn and in-budget prep preserves both exact deadlines.
    assert spawned == ["launched"]
    assert len(captured_deadlines) == 1
    expected_deadline_s = 101.5
    expected_point_deadline_s = 101.0
    assert captured_deadlines[0][0] == expected_deadline_s
    assert captured_deadlines[0][1] == expected_point_deadline_s


def test_should_preserve_deadline_and_recheck_before_spawn_when_preempted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: controller deadline 101 s sampled at 100 s, then preempted to 103 s before send.
    clock_ns = [100_000_000_000]
    deadline_ns = 101_000_000_000
    sent_requests: list[JsonObject] = []

    def fake_perf_ns() -> int:
        current = clock_ns[0]
        clock_ns[0] = 103_000_000_000
        return current

    def fake_exchange(request: JsonObject) -> JsonObject:
        sent_requests.append(request)
        return {"kind": "session_ack"}

    monkeypatch.setattr(time, "perf_counter_ns", fake_perf_ns)
    monkeypatch.setattr(time, "monotonic", lambda: clock_ns[0] / 1_000_000_000)
    # When: opening the session after preemption and advancing past deadline in each sampler.
    decl = SessionDeclaration("sample", "forward", 60, 10, {}, {}, point_deadline_ns=deadline_ns)
    OrdinarySessionClient(fake_exchange, decl, {}, tmp_path)
    assert sent_requests[0]["point_deadline_monotonic_ns"] == deadline_ns

    work_dir = tmp_path / "sample"
    work_dir.mkdir()
    now_s = [100.0]
    spawned: list[str] = []

    def advance_past_deadline(*_args: object, **_kw: object) -> object:
        now_s[0] = 103.0
        return SimpleNamespace()

    def fake_spawn(*_args: object, **_kw: object) -> tuple[object, None, int]:
        spawned.append("launched")
        return SimpleNamespace(pid=12345), None, 1

    monkeypatch.setattr(time, "monotonic", lambda: now_s[0])
    monkeypatch.setattr(
        worker_mod,
        "_prepare_session_state",
        lambda *_a: (SimpleNamespace(), SimpleNamespace(), {}, {}),
    )
    monkeypatch.setattr(worker_mod, "authenticated_shell_launch", lambda *_a: nullcontext(None))
    monkeypatch.setattr(worker_mod, "has_exclusive_gpu_lease", lambda: False)
    monkeypatch.setattr(worker_mod, "_start_engine_process", fake_spawn)
    open_req = _open_request("sess-2")
    bundle_fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        monkeypatch.setattr(worker_mod, "UtilizationSampler", advance_past_deadline)
        monkeypatch.setattr(worker_mod, "MemorySampler", lambda **_kw: SimpleNamespace())
        with pytest.raises(BenchmarkError) as err_util:
            worker_mod._start_ordinary_session(0, bundle_fd, open_req, "a" * 64)
        now_s[0] = 100.0
        monkeypatch.setattr(worker_mod, "UtilizationSampler", lambda **_kw: SimpleNamespace())
        monkeypatch.setattr(worker_mod, "MemorySampler", advance_past_deadline)
        with pytest.raises(BenchmarkError) as err_mem:
            worker_mod._start_ordinary_session(0, bundle_fd, open_req, "a" * 64)
    finally:
        os.close(bundle_fd)
    # Then: controller preserves deadline_ns and sampler expiry blocks spawn with wall limit.
    assert err_util.value.code == "BENCH_POINT_WALL_LIMIT"
    assert err_mem.value.code == "BENCH_POINT_WALL_LIMIT"
    assert spawned == []


def _install_train_run_delay_hook(
    monkeypatch: pytest.MonkeyPatch, marker: Path, delay_s: float
) -> None:
    orig_prepare = train_e2e._prepare_timed_fake_engine

    def prepare_with_delay(
        work_tmp: Path, step_delay_s: float, finish_per_step_s: float
    ) -> tuple[Path, Path, Path, Path]:
        root, plan_p, log, executable = orig_prepare(work_tmp, step_delay_s, finish_per_step_s)
        source = executable.read_text(encoding="utf-8")
        anchor = '                completed += cmd["work_count"]'
        hook = (
            f"                if Path({str(marker)!r}).exists():\n"
            f"                    time.sleep({delay_s})\n"
            f"{anchor}"
        )
        executable.write_text(source.replace(anchor, hook, 1), encoding="utf-8")
        executable.chmod(0o755)
        return root, plan_p, log, executable

    monkeypatch.setattr(train_e2e, "_prepare_timed_fake_engine", prepare_with_delay)


def test_should_cap_warmup_and_isolate_trajectory_when_scored_warmup_hits_limit() -> None:
    # Given: 6 prescribed warm-up steps with a 600 s cap and three acknowledged 201 s RUN(1)s.
    params = valid_train_parameters(cycle_length=2)
    require_object(params["session_time_budget"], "budget")["warm_time_cap_seconds"] = 600
    budget = TrainTimeBudget.from_parameters(params)
    plan = TrainSessionPlan("score", budget, 1, 6, 1, measured_intervals=3)
    three_slow_warm = [TrainExchange("warm", 1, 201_000_000_000)] * 3
    # When: stepping the plan, deriving the capped session record, and assessing repeatability.
    next_step = plan.next_run(three_slow_warm)
    full_history = [*three_slow_warm, *[TrainExchange("measured", 1, 10_000_000_000)] * 3]
    outcome = train_session_mod.TrainSessionOutcome(
        stop="policy_complete",
        overrun=None,
        allowance=10,
        load_to_ready_ns=1_000,
        finish_duration_ns=1_000,
        result_digest="a" * 64,
    )
    capped_rec = train_session_mod.derive_train_session_record(plan, full_history, outcome)
    full_rec = {
        **capped_rec,
        "completed_total_work": _NINE_INTERVALS,
        "final_state_digest": "b" * 64,
    }
    rep_obs = assess_train_repeatability([full_rec, capped_rec, full_rec], declared_repeatable=True)
    groups = {
        int(str(require_object(group, "group")["completed_total_work"])): require_object(
            group, "group"
        )
        for group in require_array(rep_obs["step_groups"], "step_groups")
    }
    # Then: warm-up stops at warm_time_cap and isolates the shorter trajectory group.
    assert next_step == ("measured", 1)
    assert capped_rec["warm_round_count"] == _THREE_INTERVALS
    assert capped_rec["warm_end"] == "warm_time_cap"
    assert capped_rec["warm_stable"] is False
    assert capped_rec["completed_total_work"] == _SIX_INTERVALS
    assert groups[_SIX_INTERVALS]["comparable"] is False
    assert groups[_NINE_INTERVALS]["comparable"] is True
    assert rep_obs["comparison_status"] == "matched"


def _run_start_one_warmup_cap_scenario(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, expire_after_start_one: bool
) -> tuple[JsonObject, JsonObject, JsonObject]:
    marker = tmp_path / f"cap-start-one-{'partial' if expire_after_start_one else 'full'}.flag"
    _install_train_run_delay_hook(monkeypatch, marker, 0.60)
    orig_perf = time.perf_counter_ns
    clock_offset = {"ns": 0}
    orig_observe = train_collection.TrainSessionCollector._observe

    def slow_start_one(
        self: train_collection.TrainSessionCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        if stage == "score" and ordinal == 1:
            marker.write_text("slow", encoding="utf-8")
        else:
            marker.unlink(missing_ok=True)
        try:
            res = orig_observe(self, stage, ordinal, counts)
        finally:
            marker.unlink(missing_ok=True)
        if expire_after_start_one and stage == "score" and ordinal == 1 and res is not None:
            clock_offset["ns"] += BOUNDARY_ADVANCE_NS
        return res

    live_params = _train_params_with_limit(BOUNDARY_LIMIT_SECONDS)
    require_object(live_params["sampling"], "sampling")["stable_ratio_max"] = "2.00"
    live_budget = require_object(live_params["session_time_budget"], "budget")
    live_budget["warm_round_target_ns"] = 1_000_000
    live_budget["warm_minimum_ns"] = 150_000_000
    live_budget["warm_maximum_ns"] = 500_000_000
    live_budget["min_warm_rounds"] = 6
    live_budget["warm_time_cap_seconds"] = 1
    live_budget["target_duration_ns"] = 1_000_000
    if expire_after_start_one:
        monkeypatch.setattr(time, "perf_counter_ns", lambda: orig_perf() + clock_offset["ns"])
    monkeypatch.setattr(train_collection.TrainSessionCollector, "_observe", slow_start_one)
    bundle, raw = train_e2e._run_collector_point(
        tmp_path, step_delay_s=0.015, parameters=live_params
    )
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_collected_env(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    row = _export_real_training_row(monkeypatch, bundle, raw, report)
    return metadata, report, row


def test_should_replay_and_label_warmup_cap_when_scored_training_start_is_capped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a scored training scenario where Start 1 hits the 1-second warm-up time cap.
    # When: running the collector, replaying metadata, and exporting the public row.
    metadata, report, row = _run_start_one_warmup_cap_scenario(
        tmp_path, monkeypatch, expire_after_start_one=False
    )
    iv_recs = [
        require_object(
            require_object(require_object(iv, "iv")["sample"], "s")["session_time_budget"], "rec"
        )
        for iv in require_array(metadata["intervals"], "intervals")
    ]
    r_warm = int(str(require_object(metadata["frozen"], "frozen")["R_warm"]))
    # Then: replay passes, labels include warmup_cut_by_time_cap only, and no retry triggers.
    assert int(str(iv_recs[1]["warm_round_count"])) < r_warm
    assert iv_recs[1]["warm_end"] == "warm_time_cap"
    assert int(str(iv_recs[1]["completed_total_work"])) < int(
        str(iv_recs[0]["completed_total_work"])
    )
    labels = list(require_array(require_object(row["measurements"], "m")["labels"], "labels"))
    assert LABEL_WARMUP_CUT_BY_TIME_CAP in labels
    assert LABEL_WARMUP_DID_NOT_SETTLE not in labels
    assert classify_retry_trigger(report) is None


def test_should_keep_both_partial_and_warmup_cap_labels_when_partial_training_start_hits_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a scored training scenario that hits the warm-up cap and then expires after Start 1.
    # When: running the collector, replaying metadata, and exporting the public row.
    _metadata, report, row = _run_start_one_warmup_cap_scenario(
        tmp_path, monkeypatch, expire_after_start_one=True
    )
    measurements = require_object(row["measurements"], "measurements")
    # Then: the row keeps both warmup_cut_by_time_cap and partial labels with no retry.
    assert measurements["repeat_count"] == _SIX_INTERVALS
    labels = list(require_array(measurements["labels"], "labels"))
    assert labels == [LABEL_WARMUP_CUT_BY_TIME_CAP, LABEL_PARTIAL]
    assert classify_retry_trigger(report) is None


def test_should_keep_default_limit_in_tests_only_when_checking_time_budget_core() -> None:
    # Given: the production time_budget_core module and test fixture point wall-time constant.
    # When: inspecting module attributes and configured wall-time limits.
    # Then: production omits the default point limit while test and step constants match 5400/3600.
    assert not hasattr(time_budget_core, "DEFAULT_POINT_WALL_TIME_LIMIT_SECONDS")
    assert TEST_POINT_WALL_TIME_LIMIT_SECONDS == _EXPECTED_POINT_WALL_LIMIT_SECONDS
    assert time_budget_core.MAXIMUM_STEP_SAFETY_LIMIT_SECONDS == _STEP_CAP_SECONDS


@pytest.mark.parametrize("training", [False, True], ids=["forward", "training"])
def test_should_report_no_time_and_90_minute_limit_when_zero_intervals_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, training: bool
) -> None:
    # Given: a zero-interval bundle stopped by the 90-minute point wall-time limit.
    bundle = tmp_path / f"zero-interval-{'train' if training else 'fwd'}"
    bundle.mkdir()
    plan_id, profile_id, pub_raw, pub_report = _controlled_bundle_documents(
        root=ROOT, training=training
    )
    params = require_object(pub_raw["measurement_parameters"], "parameters")
    params["session_time_budget"] = {
        "point_wall_time_limit_seconds": _EXPECTED_POINT_WALL_LIMIT_SECONDS,
    }
    session_key = "train_session" if training else "forward_session"
    speed_key = "training_speed" if training else "inference_speed"
    expected_text = did_not_finish_within_budget_text(_EXPECTED_POINT_WALL_LIMIT_SECONDS)
    pub_raw[session_key] = {
        "outcome": "unmeasurable_within_plan_limits",
        "limit_reason": POINT_WALL_TIME_LIMIT_REASON,
        "intervals": [],
    }
    pub_report["measurement_parameters"] = params
    pub_report[session_key] = pub_raw[session_key]
    pub_report[speed_key] = {"status": "not_measured", "reason": expected_text}
    pub_report["precision"] = None
    if training:
        pub_report["plan_id"] = f"cpp-hip-training-{profile_id}"
        pub_report["reason"] = (
            f"training_numerics_not_verified; unmeasurable_within_plan_limits; "
            f"finish_growth_not_assessed; {expected_text}"
        )
    else:
        pub_report["repeatability"] = {"status": "not_assessed"}
        pub_report["scaling_check"] = {"status": "not_assessed", "smaller": None, "larger": None}
        pub_report["reason"] = (
            "inference_numerics_not_verified; unmeasurable_within_plan_limits; "
            "scaling_check_not_assessed; repeatability_not_assessed"
        )
    _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
    # When: exporting the forward or training public result row.
    row = (
        public_training_result_row(TrainingResultRequest(ROOT, bundle, "cpp-hip", profile_id))
        if training
        else public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))
    )
    # Then: outcome is ran_unusable with no median and the 90-minute budget reason.
    assert row["outcome"] == "ran_unusable"
    measurements = require_object(row["measurements"], "measurements")
    assert "median" not in measurements
    assert measurements["reason_code"] == DID_NOT_FINISH_WITHIN_TIME_BUDGET_REASON
    assert measurements["budget_seconds"] == _EXPECTED_POINT_WALL_LIMIT_SECONDS
    assert expected_text == "not measured: did not finish within the 90-minute time budget"


@pytest.mark.parametrize("remaining_ns", [2_900_000_000, 700_000_000], ids=["2900ms", "700ms"])
def test_should_replay_cleanly_when_training_collector_hits_subsecond_point_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, remaining_ns: int
) -> None:
    # Given: a live training collector where 2.9s or 0.7s remains as Start 1 opens and expires.
    params = _train_params_with_limit(BOUNDARY_LIMIT_SECONDS)
    arm_marker = tmp_path / f"subsec-arm-{remaining_ns}.flag"
    reached_marker = tmp_path / f"subsec-reached-{remaining_ns}.flag"
    clock_offset = {"ns": 0}
    orig_observe = train_collection.TrainSessionCollector._observe
    orig_prepare = train_e2e._prepare_timed_fake_engine

    def prepare_with_reach_hook(
        work_tmp: Path, step_delay_s: float, finish_per_step_s: float
    ) -> tuple[Path, Path, Path, Path]:
        root, plan_p, log, executable = orig_prepare(work_tmp, step_delay_s, finish_per_step_s)
        source = executable.read_text(encoding="utf-8")
        anchor = '                completed += cmd["work_count"]'
        hook = engine_reach_and_wait_hook(
            "                ", "run", arm_marker, reached_marker, anchor
        )
        executable.write_text(source.replace(anchor, hook, 1), encoding="utf-8")
        executable.chmod(0o755)
        return root, plan_p, log, executable

    def arm_and_shift(
        self: train_collection.TrainSessionCollector, stage: str, ordinal: int, counts: JsonObject
    ) -> JsonObject | None:
        result = orig_observe(self, stage, ordinal, counts)
        if stage == "score" and ordinal == 0 and result is not None:
            target_now = self.point_deadline_ns - remaining_ns
            current_now = time.perf_counter_ns()
            if target_now > current_now:
                clock_offset["ns"] += target_now - current_now
            arm_marker.write_text("arm", encoding="utf-8")
        elif result is None:
            arm_marker.unlink(missing_ok=True)
        return result

    install_controlled_deadline_clock(monkeypatch, reached_marker, extra_offset_ns=clock_offset)
    monkeypatch.setattr(train_e2e, "_prepare_timed_fake_engine", prepare_with_reach_hook)
    monkeypatch.setattr(train_collection.TrainSessionCollector, "_observe", arm_and_shift)
    # When: Start 1 opens with 2.9s or 0.7s remaining and enters RUN past the controlled deadline.
    bundle, raw = train_e2e._run_collector_point(tmp_path, step_delay_s=0.005, parameters=params)
    # Then: collector records point_wall_time_limit_seconds at >= deadline and replay PASSES.
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    assert metadata["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
    assert metadata["outcome"] == "scored_outside_plan_limits"
    assert len(require_array(metadata["intervals"], "intervals")) == 1
