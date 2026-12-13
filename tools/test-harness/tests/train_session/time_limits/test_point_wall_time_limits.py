"""Focused tests for hard outer point deadlines, subsecond precision, and policy-first stop."""

from __future__ import annotations

import copy
import time
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import reference, synthetic_fitness
from benchmark_source_support import committed_synthetic_source_identity
from forward_session.session_repo_support import forward_session_repository
from kamerton_benchmark.forward_session import time_budget_collection as fwd_collection
from kamerton_benchmark.forward_session.time_budget_replay import verify_time_budget_metadata
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.machine import measurement_cpu, measurement_fitness
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.session_measurement import SESSION_TIMING_SCOPE
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.publication.public_rows.export import (
    ForwardResultRequest,
    public_forward_result_row,
)
from kamerton_benchmark.publication.public_rows.validation import (
    LABEL_PARTIAL,
    PARTIAL_ESTIMATE_NOTE,
)
from kamerton_benchmark.results.busy_retries import MACHINE_BUSY
from kamerton_benchmark.results.point_retries import classify_retry_trigger
from kamerton_benchmark.runtime import runtime_identity
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient
from kamerton_benchmark.time_budget.time_budget_core import POINT_WALL_TIME_LIMIT_REASON
from kamerton_benchmark.train_session import collection as train_collection
from kamerton_benchmark.train_session.errors import StepSafetyLimitError
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.policy import TrainSessionPlan
from kamerton_benchmark.train_session.replay import verify_train_session_metadata
from kamerton_benchmark.train_session.report import derive_train_session_report
from kamerton_benchmark.train_session.session_limits import StepDispatchSpec, run_one_step
from meas_policy_test_support import (
    FAST_FORWARD_TIME_BUDGET,
    install_synthetic_meas_policy,
)
from publication.test_public_result_bundle_export import (
    ROOT,
    _controlled_bundle_documents,
    _install_bundle_fixture,
)
from supervision.test_benchmark_processor_use import producer_windows

from train_session import test_train_session_end_to_end as train_e2e
from train_session.test_benchmark_method_end_to_end import _stabilize_collected_env
from train_session.test_benchmark_method_guarantees import _export_real_training_row
from train_session.test_train_session_policy import valid_train_parameters
from train_session.test_train_session_report import _synthetic_session_start
from train_session.time_limits.point_wall_deadline_support import (
    BOUNDARY_LIMIT_SECONDS,
    WATCHDOG_LIMIT_SECONDS,
    advance_clock_after_start,
    arm_marker_after_start_zero,
    engine_reach_and_wait_hook,
    install_controlled_deadline_clock,
)

_REPORT_SCHEMA = "kamerton.benchmark-measurement-report/v1"
_THREE_INTERVALS = 3
_SIX_INTERVALS = 6
_NINE_INTERVALS = 9
_LAST_START_ORDINAL = 2
_TWO_POINT_NINE_MS = 2_900
_SEVEN_HUNDRED_MS = 700
_FAST_STEP_NS = 200_000_000
_STEP_CAP_SECONDS = 3_600


def _patch_forward_host_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime_identity, "source_identity", committed_synthetic_source_identity)
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    monkeypatch.setattr(measurement_fitness, "observe_fitness", synthetic_fitness)
    monkeypatch.setattr(
        measurement_cpu, "_observe_window", lambda _proc_root: dict(producer_windows([1])[0])
    )


def _configure_forward_point_limit(
    repo_root: Path,
    plan_path: Path,
    *,
    limit_seconds: int,
    delay_hook: tuple[str, Path, Path] | None = None,
) -> None:
    short_budget = dict(FAST_FORWARD_TIME_BUDGET)
    short_budget["warm_round_target_ns"] = 10_000_000
    short_budget["warm_minimum_ns"] = 25_000_000
    short_budget["warm_maximum_ns"] = 2_000_000_000
    short_budget["target_duration_ns"] = 20_000_000
    short_budget["scored_run_budget_seconds"] = limit_seconds
    short_budget["point_wall_time_limit_seconds"] = limit_seconds
    _normative, meas_sha = install_synthetic_meas_policy(repo_root, forward_budget=short_budget)
    plan_doc = load_json(plan_path, "plan")
    params = require_object(plan_doc["measurement_parameters"], "parameters")
    plan_budget = require_object(params["session_time_budget"], "budget")
    plan_budget["warm_round_target_ns"] = 10_000_000
    plan_budget["warm_minimum_ns"] = 25_000_000
    plan_budget["warm_maximum_ns"] = 2_000_000_000
    plan_budget["target_duration_ns"] = 20_000_000
    plan_budget["scored_run_budget_seconds"] = limit_seconds
    plan_budget["point_wall_time_limit_seconds"] = limit_seconds
    require_object(plan_doc["decision_digests"], "digests")["MEAS-001"] = meas_sha
    if delay_hook is not None:
        delay_phase, arm_marker, reached_marker = delay_hook
        cell = require_object(require_array(plan_doc["cells"], "cells")[0], "cell")
        route = require_object(cell["route_binding"], "route")
        executable = Path(str(require_array(route["argv"], "argv")[0]))
        source = executable.read_text(encoding="utf-8")
        anchor = (
            '            completed += cmd["work_count"]'
            if delay_phase == "run"
            else "            outputs = []"
        )
        hook = engine_reach_and_wait_hook(
            "            ", delay_phase, arm_marker, reached_marker, anchor
        )
        assert anchor in source
        executable.write_text(source.replace(anchor, hook, 1), encoding="utf-8")
        executable.chmod(0o755)
        outputs = require_array(route["build_outputs"], "build_outputs")
        for idx, value in enumerate(outputs):
            row = require_object(value, "output")
            if repo_root / str(row["path"]) == executable:
                outputs[idx] = reference(repo_root, str(row["path"]))
    plan_path.write_bytes(canonical_json_bytes(plan_doc))


def _train_params_with_limit(limit_seconds: int) -> JsonObject:
    params = train_e2e._fast_train_parameters()
    budget = require_object(params["session_time_budget"], "budget")
    budget["warm_round_target_ns"] = 10_000_000
    budget["warm_minimum_ns"] = 25_000_000
    budget["warm_maximum_ns"] = 2_000_000_000
    budget["min_warm_rounds"] = 1
    budget["target_duration_ns"] = 15_000_000
    budget["scored_run_budget_seconds"] = limit_seconds
    budget["point_wall_time_limit_seconds"] = limit_seconds
    return params


def _stabilize_training_point_noise(metadata: JsonObject) -> None:
    """Clear host-load jitter on warm-up stability after replay verification."""
    _stabilize_collected_env(metadata)
    entries = [
        require_object(metadata["calibration"], "cal"),
        *(
            require_object(item, "interval")
            for item in require_array(metadata["intervals"], "intervals")
        ),
    ]
    for entry in entries:
        budget = require_object(
            require_object(entry["sample"], "sample")["session_time_budget"], "budget"
        )
        if budget.get("warm_end") != "warm_time_cap":
            budget["warm_stable"] = True


def _export_forward_row_for_bundle(
    monkeypatch: pytest.MonkeyPatch, bundle: Path, raw: JsonObject, report: JsonObject
) -> JsonObject:
    plan_id, profile_id, pub_raw, pub_report = _controlled_bundle_documents(
        root=ROOT, training=False
    )
    pub_raw["measurement_parameters"] = raw["measurement_parameters"]
    pub_raw["forward_session"] = raw["forward_session"]
    pub_report.update(
        {
            "measurement_parameters": raw["measurement_parameters"],
            "forward_session": raw["forward_session"],
            "inference_speed": report["inference_speed"],
            "interval_estimates_ns_per_forward": report["interval_estimates_ns_per_forward"],
            "precision": report["precision"],
            "scaling_check": report["scaling_check"],
            "repeatability": report["repeatability"],
            "start_schedule_summary": report["start_schedule_summary"],
            "reason": str(report["reason"]),
        }
    )
    _install_bundle_fixture(monkeypatch, bundle, pub_raw, pub_report)
    return public_forward_result_row(ForwardResultRequest(ROOT, profile_id, plan_id, bundle))


@pytest.mark.parametrize("delay_phase", ["run", "finish"], ids=["delay-run", "delay-finish"])
def test_should_cut_off_forward_session_when_run_or_finish_exceeds_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delay_phase: str
) -> None:
    # Given: a forward point whose Start 1 synchronizes on RUN or FINISH and advances the
    # worker's controlled deadline clock past the outer watchdog once the command is entered.
    arm_marker = tmp_path / f"arm-fwd-{delay_phase}.flag"
    reached_marker = tmp_path / f"reached-fwd-{delay_phase}.flag"
    fake = forward_session_repository(tmp_path / f"fwd-delay-{delay_phase}")
    _configure_forward_point_limit(
        fake.root,
        fake.plan,
        limit_seconds=WATCHDOG_LIMIT_SECONDS,
        delay_hook=(delay_phase, arm_marker, reached_marker),
    )
    _patch_forward_host_stubs(monkeypatch)
    install_controlled_deadline_clock(monkeypatch, reached_marker)
    arm_marker_after_start_zero(monkeypatch, fwd_collection.TimeBudgetCollector, arm_marker)
    # When: executing the real supervised forward job across the synchronized RUN/FINISH.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan),
            expected_revision=0,
            client_request_id=f"fwd-delay-{delay_phase}",
        )
        result = run_queued_job(fake.root, store)
    bundle = fake.root / "build/benchmark" / str(require_array(result["result_bundles"], "b")[0])
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    report = load_json(bundle / "report.json", "report", canonical=True)
    profile = load_json(bundle / "profile.json", "profile", canonical=True)
    verify_time_budget_metadata(bundle, raw, profile)
    row = _export_forward_row_for_bundle(monkeypatch, bundle, raw, report)
    # Then: the command was reached, SessionPipe enforces BENCH_POINT_WALL_LIMIT, and Start 0
    # survives as partial with no retry.
    assert reached_marker.is_file()
    assert reached_marker.read_text(encoding="utf-8") == delay_phase
    meta = require_object(raw["forward_session"], "forward_session")
    stop_rec = require_object(meta["point_wall_stop"], "point_wall_stop")
    term_ref = require_object(stop_rec["terminal_record"], "terminal_record")
    term_doc = load_json(bundle / str(term_ref["path"]), "terminal", canonical=True)
    assert term_doc["code"] == "BENCH_POINT_WALL_LIMIT"
    assert meta["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
    assert meta["outcome"] == "scored_outside_plan_limits"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["repeat_count"] == _THREE_INTERVALS
    assert require_object(measurements["check_note"], "note")["code"] == PARTIAL_ESTIMATE_NOTE
    assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")
    assert classify_retry_trigger(report) is None
    mixed = copy.deepcopy(report)
    mixed["reason"] = f"fitness_cpu_busy_exceeded; {report['reason']}"
    assert classify_retry_trigger(mixed, error_code=MACHINE_BUSY) is None


@pytest.mark.parametrize("delay_phase", ["run", "finish"], ids=["delay-run", "delay-finish"])
def test_should_cut_off_training_session_when_run_or_finish_exceeds_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, delay_phase: str
) -> None:
    # Given: a training point whose Start 1 synchronizes on RUN(1) or FINISH and advances the
    # worker's controlled deadline clock past the outer watchdog once the command is entered.
    arm_marker = tmp_path / f"arm-trn-{delay_phase}.flag"
    reached_marker = tmp_path / f"reached-trn-{delay_phase}.flag"
    orig_prepare = train_e2e._prepare_timed_fake_engine

    def prepare_with_delay(
        work_tmp: Path, step_delay_s: float, finish_per_step_s: float
    ) -> tuple[Path, Path, Path, Path]:
        root, plan, log, executable = orig_prepare(work_tmp, step_delay_s, finish_per_step_s)
        source = executable.read_text(encoding="utf-8")
        anchor = (
            '                completed += cmd["work_count"]'
            if delay_phase == "run"
            else '                by_name = {item["name"]: item for item in req["inputs"]}'
        )
        hook = engine_reach_and_wait_hook(
            "                ", delay_phase, arm_marker, reached_marker, anchor
        )
        assert anchor in source
        executable.write_text(source.replace(anchor, hook, 1), encoding="utf-8")
        executable.chmod(0o755)
        return root, plan, log, executable

    install_controlled_deadline_clock(monkeypatch, reached_marker)
    monkeypatch.setattr(train_e2e, "_prepare_timed_fake_engine", prepare_with_delay)
    arm_marker_after_start_zero(monkeypatch, train_collection.TrainSessionCollector, arm_marker)
    # When: running the real training collector, replay, report, and public row export.
    bundle, raw = train_e2e._run_collector_point(
        tmp_path,
        step_delay_s=0.005,
        parameters=_train_params_with_limit(WATCHDOG_LIMIT_SECONDS),
    )
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_training_point_noise(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    row = _export_real_training_row(monkeypatch, bundle, raw, report)
    # Then: the command was reached, SessionPipe enforces BENCH_POINT_WALL_LIMIT, and Start 0
    # survives as partial with no retry.
    assert reached_marker.is_file()
    assert reached_marker.read_text(encoding="utf-8") == delay_phase
    stop_rec = require_object(metadata["point_wall_stop"], "point_wall_stop")
    term_ref = require_object(stop_rec["terminal_record"], "terminal_record")
    term_doc = load_json(bundle / str(term_ref["path"]), "terminal", canonical=True)
    assert term_doc["code"] == "BENCH_POINT_WALL_LIMIT"
    assert metadata["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
    assert metadata["outcome"] == "scored_outside_plan_limits"
    measurements = require_object(row["measurements"], "measurements")
    assert measurements["repeat_count"] == _THREE_INTERVALS
    assert require_object(measurements["check_note"], "note")["code"] == PARTIAL_ESTIMATE_NOTE
    assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")
    assert classify_retry_trigger(report) is None


class _SubsecondFakeSession:
    def __init__(
        self,
        now_ns: list[int],
        dispatched: list[tuple[str, int, int, bool]],
        step_should_succeed: list[bool],
    ) -> None:
        self._now_ns = now_ns
        self._dispatched = dispatched
        self._step_should_succeed = step_should_succeed

    def run_with_timeout_ms(
        self,
        work_count: int,
        timeout_milliseconds: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        del observe_steady_memory, observe_gpu_memory
        self._dispatched.append(("ms", work_count, timeout_milliseconds, allow_session_overrun))
        if timeout_milliseconds == _TWO_POINT_NINE_MS:
            self._now_ns[0] += timeout_milliseconds * 1_000_000
            raise BenchmarkError("BENCH_SESSION_TIMEOUT", "command timeout")
        self._now_ns[0] += 200_000_000
        return {"duration_ns": 200_000_000}

    def run(
        self,
        work_count: int,
        *,
        observe_steady_memory: bool = False,
        observe_gpu_memory: bool = False,
        timeout_seconds: int | None = None,
        allow_session_overrun: bool = False,
    ) -> JsonObject:
        del observe_steady_memory, observe_gpu_memory
        self._dispatched.append(("s", work_count, timeout_seconds or 0, allow_session_overrun))
        if self._step_should_succeed[0]:
            elapsed = _STEP_CAP_SECONDS * 1_000_000_000 - 1
            self._now_ns[0] += elapsed
            return {"duration_ns": elapsed}
        self._now_ns[0] += _STEP_CAP_SECONDS * 1_000_000_000
        raise BenchmarkError("BENCH_SESSION_TIMEOUT", "step hang")


def test_should_preserve_subsecond_deadlines_when_dispatching_training_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a training budget with 3600s step cap and a deterministic fake monotonic clock.
    params = valid_train_parameters(cycle_length=2)
    require_object(params["session_time_budget"], "budget")["step_safety_limit_seconds"] = (
        _STEP_CAP_SECONDS
    )
    plan = TrainSessionPlan("score", TrainTimeBudget.from_parameters(params), 1, 1, 1)
    now_ns = [10_000_000_000]
    monkeypatch.setattr(time, "perf_counter_ns", lambda: now_ns[0])
    dispatched: list[tuple[str, int, int, bool]] = []
    step_should_succeed = [False]
    fake_session = cast(
        OrdinarySessionClient, _SubsecondFakeSession(now_ns, dispatched, step_should_succeed)
    )
    # When: 2.9s remains (timeout), 0.7s remains (succeeds), 5000s (1ns before cap & at 3600s cap).
    ctx_2_9 = cast(MeasurementContext, SimpleNamespace(deadline_ns=now_ns[0] + 2_900_000_000))
    with pytest.raises(BenchmarkError) as err_2_9:
        run_one_step(
            ctx_2_9, fake_session, plan, (Path("w"), {}, False), StepDispatchSpec("measured", 1)
        )
    ctx_0_7 = cast(MeasurementContext, SimpleNamespace(deadline_ns=now_ns[0] + 700_000_000))
    ack_0_7 = run_one_step(
        ctx_0_7, fake_session, plan, (Path("w"), {}, False), StepDispatchSpec("measured", 1)
    )
    step_should_succeed[0] = True
    ctx_5000_ok = cast(
        MeasurementContext, SimpleNamespace(deadline_ns=now_ns[0] + 5_000 * 1_000_000_000)
    )
    ack_before_cap = run_one_step(
        ctx_5000_ok, fake_session, plan, (Path("w"), {}, False), StepDispatchSpec("measured", 1)
    )
    step_should_succeed[0] = False
    work_dir = tmp_path / "step-cap-work"
    work_dir.mkdir()
    (work_dir / "session-terminal.json").write_bytes(
        canonical_json_bytes(
            {
                "kind": "session_terminal",
                "code": "BENCH_SESSION_TIMEOUT",
                "status": "failed",
                "descendant_cleanup_status": "linux_subreaper_procfs_survivors_terminated",
            }
        )
    )
    with closing(FileStore(tmp_path / "step-cap-store")) as store:
        ctx_5000_hang = cast(
            MeasurementContext,
            SimpleNamespace(
                deadline_ns=now_ns[0] + 5_000 * 1_000_000_000,
                store=store,
                bundle=tmp_path,
                plan=SimpleNamespace(plan_id="train-step-cap-test"),
            ),
        )
        with pytest.raises(StepSafetyLimitError) as err_step_cap:
            run_one_step(
                ctx_5000_hang,
                fake_session,
                plan,
                (work_dir, {"stage": "score", "ordinal": 0}, False),
                StepDispatchSpec("measured", 1),
            )
    # Then: subsecond point deadlines stay distinct from the 3600 s step safety cap.
    assert err_2_9.value.code == "BENCH_POINT_WALL_LIMIT"
    assert not isinstance(err_2_9.value, StepSafetyLimitError)
    assert ack_0_7["duration_ns"] == _FAST_STEP_NS
    assert ack_before_cap["duration_ns"] == _STEP_CAP_SECONDS * 1_000_000_000 - 1
    assert isinstance(err_step_cap.value, StepSafetyLimitError)
    assert dispatched == [
        ("ms", 1, _TWO_POINT_NINE_MS, True),
        ("ms", 1, _SEVEN_HUNDRED_MS, True),
        ("s", 1, _STEP_CAP_SECONDS, True),
        ("s", 1, _STEP_CAP_SECONDS, True),
    ]


@pytest.mark.parametrize("expire_after_ordinal", [1, 2], ids=["middle-start", "last-start"])
def test_should_complete_or_stop_partial_cleanly_when_forward_deadline_passes_after_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expire_after_ordinal: int
) -> None:
    # Given: a forward point whose deadline passes right after Start 1 (middle) or Start 2 (last).
    fake = forward_session_repository(tmp_path / f"fwd-boundary-{expire_after_ordinal}")
    _configure_forward_point_limit(fake.root, fake.plan, limit_seconds=BOUNDARY_LIMIT_SECONDS)
    _patch_forward_host_stubs(monkeypatch)
    advance_clock_after_start(monkeypatch, fwd_collection.TimeBudgetCollector, expire_after_ordinal)
    # When: executing the queued forward job and replaying the retained bundle.
    with closing(FileStore(fake.root / "build/benchmark")) as store:
        store.add_job(
            load_plan(fake.root, fake.plan),
            expected_revision=0,
            client_request_id=f"fwd-boundary-{expire_after_ordinal}",
        )
        result = run_queued_job(fake.root, store)
    bundle = fake.root / "build/benchmark" / str(require_array(result["result_bundles"], "b")[0])
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    report = load_json(bundle / "report.json", "report", canonical=True)
    profile = load_json(bundle / "profile.json", "profile", canonical=True)
    verify_time_budget_metadata(bundle, raw, profile)
    meta = require_object(raw["forward_session"], "forward_session")
    # Then: last start completes 9 of 9 cleanly; middle start stops cleanly at 6 of 9 (partial).
    if expire_after_ordinal == _LAST_START_ORDINAL:
        assert meta["limit_reason"] is None
        assert len(require_array(report["interval_estimates_ns_per_forward"], "est")) == (
            _NINE_INTERVALS
        )
    else:
        assert meta["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
        assert meta["outcome"] == "scored_outside_plan_limits"
        row = _export_forward_row_for_bundle(monkeypatch, bundle, raw, report)
        measurements = require_object(row["measurements"], "m")
        assert measurements["repeat_count"] == _SIX_INTERVALS
        assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")


@pytest.mark.parametrize("expire_after_ordinal", [1, 2], ids=["middle-start", "last-start"])
def test_should_complete_or_stop_partial_cleanly_when_training_deadline_passes_after_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expire_after_ordinal: int
) -> None:
    # Given: a training point whose deadline passes right after Start 1 (middle) or Start 2 (last).
    params = _train_params_with_limit(BOUNDARY_LIMIT_SECONDS)
    advance_clock_after_start(
        monkeypatch, train_collection.TrainSessionCollector, expire_after_ordinal
    )
    # When: running the training collector and replaying the retained bundle.
    bundle, raw = train_e2e._run_collector_point(tmp_path, step_delay_s=0.005, parameters=params)
    verify_train_session_metadata(bundle, raw)
    metadata = require_object(raw["train_session"], "train_session")
    _stabilize_training_point_noise(metadata)
    raw.setdefault("timing_scope", SESSION_TIMING_SCOPE)
    raw.setdefault("ipc_diagnostics", [])
    raw["session_start"] = _synthetic_session_start()
    report = derive_train_session_report(raw, _REPORT_SCHEMA, ())
    # Then: last start completes 9 of 9 cleanly; middle start stops cleanly as partial 6 of 9.
    if expire_after_ordinal == _LAST_START_ORDINAL:
        assert metadata["limit_reason"] is None
        assert len(require_array(report["interval_estimates_ns_per_step"], "est")) == (
            _NINE_INTERVALS
        )
    else:
        assert metadata["limit_reason"] == POINT_WALL_TIME_LIMIT_REASON
        assert metadata["outcome"] == "scored_outside_plan_limits"
        row = _export_real_training_row(monkeypatch, bundle, raw, report)
        measurements = require_object(row["measurements"], "m")
        assert measurements["repeat_count"] == _SIX_INTERVALS
        assert LABEL_PARTIAL in require_array(measurements["labels"], "labels")
