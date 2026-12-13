"""Queued end-to-end records-only and correctness tests for the training step safety limit."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest
from benchmark_adaptive_worker_support import run_queued_job, stub_build
from benchmark_measurement_support import create_measurement_repository
from benchmark_support import file_digest
from benchmark_train_support import create_training_repository
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    canonical_json_bytes,
    load_json,
    require_array,
    require_object,
)
from kamerton_benchmark.measurement import measurement_routes
from kamerton_benchmark.measurement.measurement_replay import ReplayContext
from kamerton_benchmark.models import load_plan
from kamerton_benchmark.results.verify import verify_result_bundle
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.train_session.step_safety import verify_step_safety_stop

from train_session.test_train_session_end_to_end import _timed_cyclic_engine_source
from train_session.test_train_session_step_safety_live import (
    _EXPECTED_PID_COUNT,
    _EXPECTED_STEP_SAFETY_REASON,
    _EXPECTED_TERMINATED_STATUS,
    _STEP_LIMIT_OVERRIDE,
    _patch_fake_engine,
    _pid_alive,
    _validate_train_schema_def,
)


def _configure_queued_train_budget(
    root: Path, plan: Path, *, scored_budget_seconds: int, step_limit: int
) -> None:
    policy_path = root / "spec/decisions/MEAS-001.json"
    policy_doc = load_json(policy_path, "fake MEAS-001")
    budget_sel = require_object(
        require_object(
            require_object(policy_doc["normative_value"], "n")[
                "ordinary_train_session_completed_work"
            ],
            "t",
        )["selected_time_budget"],
        "b",
    )
    budget_sel["step_safety_limit_seconds"] = step_limit
    budget_sel["scored_run_budget_seconds"] = scored_budget_seconds
    policy_path.write_bytes(canonical_json_bytes(policy_doc))
    plan_doc = load_json(plan, "fake plan")
    require_object(plan_doc["decision_digests"], "d")["MEAS-001"] = file_digest(policy_path)
    plan_budget = require_object(
        require_object(plan_doc["measurement_parameters"], "p")["session_time_budget"], "b"
    )
    plan_budget["step_safety_limit_seconds"] = step_limit
    plan_budget["scored_run_budget_seconds"] = scored_budget_seconds
    plan.write_bytes(canonical_json_bytes(plan_doc))


def _setup_queued_stalling_repo(
    tmp_path: Path, *, kind: str, scored_budget_seconds: int = 30
) -> tuple[Path, Path, Path]:
    pid_log = tmp_path / "queued-pids.txt"
    base_fake = create_training_repository(tmp_path)
    _patch_fake_engine(base_fake.root, pid_log=pid_log, stall_on_session=1)
    fake = create_measurement_repository(tmp_path, kind=kind, fake=base_fake)
    _configure_queued_train_budget(
        fake.root,
        fake.plan,
        scored_budget_seconds=scored_budget_seconds,
        step_limit=_STEP_LIMIT_OVERRIDE,
    )
    return fake.root, fake.plan, pid_log


def _setup_queued_slow_correctness_repo(
    tmp_path: Path, *, step_delay_s: float, scored_budget_seconds: int, step_limit: int
) -> tuple[Path, Path]:
    base_fake = create_training_repository(tmp_path)
    executable = (
        base_fake.root
        / "build/dotnet/bin/Kamerton.Educational.Runner/Release/net11.0"
        / "kamerton-engine-dotnet_educational"
    )
    executable.write_text(
        _timed_cyclic_engine_source(
            executable.read_text(encoding="utf-8"), step_delay_s=step_delay_s
        ),
        encoding="utf-8",
    )
    executable.chmod(0o755)
    fake = create_measurement_repository(tmp_path, kind="correctness", fake=base_fake)
    _configure_queued_train_budget(
        fake.root, fake.plan, scored_budget_seconds=scored_budget_seconds, step_limit=step_limit
    )
    return fake.root, fake.plan


def test_should_replay_full_records_only_bundle_when_step_safety_limit_stops_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a complete records-only fake repository whose engine + grandchild stalls in RUN(1)
    fake_root, fake_plan, pid_log = _setup_queued_stalling_repo(tmp_path, kind="benchmark")

    # When: running the queued job end-to-end and replaying the retained bundle hardware-free
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    store = FileStore(fake_root / "build/benchmark")
    try:
        store.add_job(
            load_plan(fake_root, fake_plan),
            expected_revision=0,
            client_request_id="step-safety-records-only",
        )
        result = run_queued_job(fake_root, store)
        bundle = fake_root / "build/benchmark" / str(require_array(result["result_bundles"], "")[0])
    finally:
        store.close()

    # Then: child and grandchild are dead, records-only state cleanup succeeded, and replay passes
    pids = [int(part) for part in pid_log.read_text().strip().split(",")]
    assert len(pids) == _EXPECTED_PID_COUNT and not _pid_alive(pids[0]) and not _pid_alive(pids[1])
    assert verify_result_bundle(bundle)["engine_executed"] is False
    raw = load_json(bundle / "raw.json", "raw", canonical=True)
    report = load_json(bundle / "report.json", "report", canonical=True)
    meta = require_object(raw["train_session"], "train_session")
    _validate_train_schema_def(meta, "trainSessionMetadata")
    assert meta["outcome"] == "unmeasurable_within_plan_limits"
    assert meta["limit_reason"] == "step_safety_limit"
    stop = require_object(meta["step_safety_stop"], "step_safety_stop")
    assert stop["reason"] == _EXPECTED_STEP_SAFETY_REASON
    assert _EXPECTED_STEP_SAFETY_REASON in str(report["reason"])
    sample_id = str(stop["sample_id"])
    state_record = load_json(
        bundle / "samples" / sample_id / "state-record.json", "state record", canonical=True
    )
    assert (state_record["status"], state_record["cleanup"]) == (
        "interrupted",
        "eligible_after_record",
    )

    # And: omitting terminal_record or removing session-terminal.json fails closed during replay
    manifest_doc = load_json(bundle / "manifest.json", "manifest", canonical=True)
    inventory = {
        str(require_object(item, "e")["path"]): require_object(item, "e")
        for item in require_array(manifest_doc["files"], "files")
    }
    tampered_raw = deepcopy(raw)
    t_stop = require_object(
        require_object(tampered_raw["train_session"], "ts")["step_safety_stop"], "stop"
    )
    t_stop["artifact_files"] = [
        item
        for item in require_array(t_stop["artifact_files"], "artifact_files")
        if require_object(item, "f")["path"] != f"samples/{sample_id}/session-terminal.json"
    ]
    with pytest.raises(BenchmarkError, match="omits terminal_record") as err_omit:
        verify_step_safety_stop(ReplayContext(bundle, tampered_raw, {}, {}, inventory, set()))
    assert err_omit.value.code == "BENCH_SESSION_REPLAY"
    (bundle / "samples" / sample_id / "session-terminal.json").unlink()
    with pytest.raises(BenchmarkError, match=r"session-terminal\.json") as err_unlink:
        verify_result_bundle(bundle)
    assert err_unlink.value.code == "BENCH_FILE_READ"


def test_should_allow_slow_correctness_step_and_fail_on_step_limit_when_running_correctness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: (1) a slow correctness RUN(1) under scored_run_budget=1s and step_safety_limit=5s
    monkeypatch.setattr(measurement_routes, "_registered_build", stub_build)
    slow_dir = tmp_path / "slow-ok"
    slow_dir.mkdir()
    slow_root, slow_plan = _setup_queued_slow_correctness_repo(
        slow_dir, step_delay_s=1.3, scored_budget_seconds=1, step_limit=5
    )
    slow_store = FileStore(slow_root / "build/benchmark")
    try:
        slow_store.add_job(
            load_plan(slow_root, slow_plan),
            expected_revision=0,
            client_request_id="correctness-slow-ok",
        )
        # When: running the slow correctness job inside step_safety_limit
        slow_result = run_queued_job(slow_root, slow_store)
        slow_bundle = (
            slow_root / "build/benchmark" / str(require_array(slow_result["result_bundles"], "")[0])
        )
    finally:
        slow_store.close()
    # Then: slow correctness finishes cleanly and verifies hardware-free
    assert verify_result_bundle(slow_bundle)["engine_executed"] is False

    # And: stalling correctness RUN(1) + grandchild past step_safety_limit=1s fails via fail_attempt
    stall_dir = tmp_path / "stall-fail"
    stall_dir.mkdir()
    fake_root, fake_plan, pid_log = _setup_queued_stalling_repo(
        stall_dir, kind="correctness", scored_budget_seconds=1
    )
    store = FileStore(fake_root / "build/benchmark")
    try:
        added, _ = store.add_job(
            load_plan(fake_root, fake_plan),
            expected_revision=0,
            client_request_id="correctness-stall",
        )
        with pytest.raises(BenchmarkError, match="ordinary session deadline expired") as err:
            run_queued_job(fake_root, store)
        assert err.value.code == "BENCH_SESSION_TIMEOUT"
        statuses = store.job_statuses(store.load_queue())
        job_row = next(row for row in statuses if row["job_id"] == added["job_id"])
        assert job_row["status"] == "failed"
        assert job_row["error_code"] == "BENCH_SESSION_TIMEOUT"
        attempt_id = str(job_row["latest_attempt_id"])
        assert store.attempt_is_terminal(attempt_id)
        terminal_files = sorted((fake_root / "build/benchmark").rglob("session-terminal.json"))
        assert len(terminal_files) == 1
        terminal_doc = load_json(terminal_files[0], "correctness terminal", canonical=True)
        assert (terminal_doc["code"], terminal_doc["descendant_cleanup_status"]) == (
            "BENCH_SESSION_TIMEOUT",
            _EXPECTED_TERMINATED_STATUS,
        )
        response_copy = terminal_files[0].with_name("worker-response.json")
        assert response_copy.is_file()
        assert (
            load_json(response_copy, "correctness worker response", canonical=True)
            == terminal_doc["ordinary_completion"]
        )
    finally:
        store.close()
    pids = [int(part) for part in pid_log.read_text().strip().split(",")]
    assert len(pids) == _EXPECTED_PID_COUNT and not _pid_alive(pids[0]) and not _pid_alive(pids[1])
