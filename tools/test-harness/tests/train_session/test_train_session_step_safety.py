"""Unit and planted-defect contract tests for the training step safety limit."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    canonical_json_bytes,
    require_object,
)
from kamerton_benchmark.measurement.measurement_execution import MeasurementContext
from kamerton_benchmark.measurement.measurement_samples import _execute_sample
from kamerton_benchmark.measurement.measurement_state_replay import _verify_launch
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.storage.queue_authority import machine_lock, release_operator_held_locks
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.engine_failure import ReportedFailure, classify_engine_failure
from kamerton_benchmark.supervision.process_supervision import (
    descendants_are_gone,
    has_clean_descendants,
)
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.supervision.session_evidence import SessionEvidenceWriter
from kamerton_benchmark.supervision.session_io import SessionPipe
from kamerton_benchmark.supervision.worker import _exchange_read_timeout
from kamerton_benchmark.supervision.worker_session import ActiveSession, SessionResources
from kamerton_benchmark.time_budget.measurement_selection import (
    train_session_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.train_session.step_safety import raise_step_safety_limit
from meas_policy_test_support import synthetic_meas_normative

_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_STEP_LIMIT_S = 3600
_EXPECTED_STEP_LIMIT_MS = 3_600_000
_OVER_STEP_LIMIT_S = 3601
_OVER_STEP_LIMIT_MS = 3_601_000
_MAX_STANDARD_TIMEOUT_S = 3600
_CLEAN_STATUS = "linux_subreaper_procfs_no_survivor_observed"
_TERMINATED_STATUS = "linux_subreaper_procfs_survivors_terminated"
_FAILED_CLEANUP_STATUS = "linux_subreaper_procfs_cleanup_failed"


_EXPECTED_STEP_LIMIT_REASON = (
    "Sixty minutes (3600 s) is the longest one training step may hold the shared machine: a "
    "stalled engine cannot hold it indefinitely, and a step that really takes longer is stopped "
    "and recorded as stopped at the step safety limit."
)


def test_should_validate_step_safety_limit_bounds_when_enforcing_worker_timeout_ceiling() -> None:
    # Given: synthetic MEAS-001 (with step_safety_limit_seconds=3600) and a policy omitting it
    live_policy = synthetic_meas_normative()
    train_proc = require_object(live_policy["ordinary_train_session_completed_work"], "train")
    assert train_proc["step_safety_limit_reason"] == _EXPECTED_STEP_LIMIT_REASON
    policy_without_limit = deepcopy(live_policy)
    require_object(
        require_object(policy_without_limit["ordinary_train_session_completed_work"], "train")[
            "selected_time_budget"
        ],
        "budget",
    ).pop("step_safety_limit_seconds")
    params = train_session_parameters(live_policy, train_cycle_length=2)

    # When: checking required presence, bounds, and two-way selection against MEAS-001
    assert (
        TrainTimeBudget.from_parameters(params).step_safety_limit_seconds == _EXPECTED_STEP_LIMIT_S
    )
    omitted = deepcopy(params)
    require_object(omitted["session_time_budget"], "budget").pop("step_safety_limit_seconds", None)
    with pytest.raises(BenchmarkError, match="step_safety_limit_seconds") as err_absent:
        TrainTimeBudget.from_parameters(omitted)
    assert err_absent.value.code == "BENCH_SCHEMA_FIELDS"
    for bad in (0, -1, _EXPECTED_STEP_LIMIT_S + 1, 7200, True, "3600"):
        broken = deepcopy(params)
        require_object(broken["session_time_budget"], "budget")["step_safety_limit_seconds"] = bad
        with pytest.raises(BenchmarkError, match="step safety limit") as err_bad:
            TrainTimeBudget.from_parameters(broken)
        assert err_bad.value.code == "BENCH_SCHEMA_TYPE"
    # Then: nonselected or synthetic undeclared step_safety_limit_seconds refuses; live MEAS passes
    with pytest.raises(
        BenchmarkError, match=r"session_time_budget\.step_safety_limit_seconds"
    ) as err_undeclared:
        validate_selected_measurement_parameters(params, policy_without_limit)
    assert err_undeclared.value.code == "BENCH_MEAS_SELECTION"
    nonselected = deepcopy(params)
    require_object(nonselected["session_time_budget"], "budget")["step_safety_limit_seconds"] = 60
    with pytest.raises(BenchmarkError, match="step_safety_limit_seconds") as err_sel:
        validate_selected_measurement_parameters(nonselected, live_policy)
    assert err_sel.value.code == "BENCH_MEAS_SELECTION"
    validate_selected_measurement_parameters(params, live_policy)


def _assert_active_session_refuses_over_step_limit() -> None:
    fake_active = object.__new__(ActiveSession)
    fake_active._closed = False
    fake_active.state = cast(
        SessionState,
        SimpleNamespace(work_limit=10, command=lambda _kind, _count: b"\x00\x00\x00\x02{}"),
    )
    bad_exchanges: tuple[JsonObject, ...] = (
        {
            "command": "run",
            "work_count": 1,
            "allow_session_overrun": True,
            "timeout_milliseconds": _OVER_STEP_LIMIT_MS,
        },
        {
            "command": "run",
            "work_count": 2,
            "allow_session_overrun": True,
            "timeout_milliseconds": _OVER_STEP_LIMIT_MS,
        },
        {
            "command": "run",
            "work_count": 1,
            "allow_session_overrun": False,
            "timeout_milliseconds": _OVER_STEP_LIMIT_MS,
        },
    )
    for bad_exchange in bad_exchanges:
        with pytest.raises(BenchmarkError, match="timeout") as err_active:
            fake_active.exchange(bad_exchange)
        assert err_active.value.code == "BENCH_SCHEMA_TYPE"


def test_should_scope_3600s_timeout_ceiling_when_commands_run_or_overrun(
    tmp_path: Path,
) -> None:
    # Given: session command requests exercising overrun RUN(1) vs RUN(N>1), non-overrun, and None
    expected_read_timeout = 3615.0
    # When: checking worker read timeout ceiling on overrun RUN(1) at 3600 s
    assert (
        _exchange_read_timeout(
            {
                "kind": "session",
                "command": "run",
                "work_count": 1,
                "allow_session_overrun": True,
                "timeout_milliseconds": _EXPECTED_STEP_LIMIT_MS,
            }
        )
        == expected_read_timeout
    )
    # Then: timeouts above 3600 s (including legacy 7200 s) and None all refuse fail-closed
    for command, work_count, overrun, timeout_ms in (
        ("run", 1, True, _OVER_STEP_LIMIT_MS),
        ("run", 1, True, 7_200_000),
        ("run", 2, True, _OVER_STEP_LIMIT_MS),
        ("run", 1, False, _OVER_STEP_LIMIT_MS),
        ("run", True, True, _OVER_STEP_LIMIT_MS),
        ("finish", None, True, _OVER_STEP_LIMIT_MS),
        ("run", 1, True, None),
    ):
        req: JsonObject = {
            "kind": "session",
            "command": command,
            "allow_session_overrun": overrun,
            "timeout_milliseconds": timeout_ms,
        }
        if work_count is not None:
            req["work_count"] = work_count
        with pytest.raises(BenchmarkError, match="timeout") as err_req:
            _exchange_read_timeout(req)
        assert err_req.value.code == "BENCH_SCHEMA_TYPE"

    # And: OrdinarySessionClient and ActiveSession enforce the exact same 3600 s ceiling
    decl = SessionDeclaration("work", "train", 300, 10, {}, {})
    client = OrdinarySessionClient(lambda _req: {"kind": "session_ack"}, decl, {}, tmp_path)
    client_calls: tuple[Callable[[], JsonObject], ...] = (
        lambda: client.run(1, timeout_seconds=_OVER_STEP_LIMIT_S, allow_session_overrun=True),
        lambda: client.run(2, timeout_seconds=_OVER_STEP_LIMIT_S, allow_session_overrun=True),
        lambda: client.run(1, timeout_seconds=_OVER_STEP_LIMIT_S, allow_session_overrun=False),
        lambda: client.finish(timeout_seconds=_MAX_STANDARD_TIMEOUT_S + 1),
    )
    for call in client_calls:
        with pytest.raises(BenchmarkError, match="command timeout") as err_client:
            call()
        assert err_client.value.code == "BENCH_SCHEMA_TYPE"
    _assert_active_session_refuses_over_step_limit()


def test_should_scope_descendant_cleanup_and_timeout_classification_when_sessions_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: fake ActiveSession exercising _join(terminate=False/True) and session_terminal fixtures
    def make_active(status: str) -> ActiveSession:
        active = object.__new__(ActiveSession)
        active._terminal_status = None
        active._tracked = set()
        active.resources = cast(
            SessionResources, SimpleNamespace(process=SimpleNamespace(pid=999999))
        )
        monkeypatch.setattr(
            "kamerton_benchmark.supervision.worker_session.terminate_descendants",
            lambda *_a, **_kw: status,
        )
        return active

    # When: joining completed sessions (terminate=False) vs stopped sessions (terminate=True)
    with pytest.raises(BenchmarkError, match="left live descendants after FINISH") as err_fin:
        make_active(_TERMINATED_STATUS)._join(terminate=False)
    assert err_fin.value.code == "BENCH_SESSION_ENGINE_EXIT"
    make_active(_CLEAN_STATUS)._join(terminate=False)
    make_active(_CLEAN_STATUS)._join(terminate=True)
    make_active(_TERMINATED_STATUS)._join(terminate=True)
    # Then: only surviving processes after stop raise BENCH_DESCENDANT_CLEANUP
    for terminate in (False, True):
        with pytest.raises(BenchmarkError, match="a person is needed") as err_fail:
            make_active(_FAILED_CLEANUP_STATUS)._join(terminate=terminate)
        assert err_fail.value.code == "BENCH_DESCENDANT_CLEANUP"

    # And: descendants_are_gone allows terminated survivors ONLY on session_terminal timeout
    valid_timeout: JsonObject = {
        "kind": "session_terminal",
        "status": "failed",
        "code": "BENCH_SESSION_TIMEOUT",
        "descendant_cleanup_status": _TERMINATED_STATUS,
    }
    assert descendants_are_gone(valid_timeout)
    assert descendants_are_gone({**valid_timeout, "kind": "error"})
    assert descendants_are_gone({"status": "succeeded", "descendant_cleanup_status": _CLEAN_STATUS})
    for rejected in (
        {**valid_timeout, "status": "succeeded"},
        {**valid_timeout, "kind": "execution"},
        {**valid_timeout, "code": "BENCH_SESSION_EOF"},
        {**valid_timeout, "descendant_cleanup_status": _FAILED_CLEANUP_STATUS},
        None,
    ):
        assert not descendants_are_gone(rejected)

    # And: non-step-safety state replay still refuses terminated survivors on failed samples
    non_step_record: JsonObject = {
        "launch_status": "terminal_response",
        "status": "failed",
        "cleanup": "eligible_after_record",
    }
    with pytest.raises(BenchmarkError, match="cleanup lacks no-consumer evidence") as err_non_step:
        _verify_launch(non_step_record, valid_timeout, has_clean_descendants)
    assert err_non_step.value.code == "BENCH_STATE_RECORD"
    _verify_launch(non_step_record, valid_timeout, descendants_are_gone)

    # And: harness timeout/cancel never reclassifies as OOM and appends any engine report detail
    oom_stderr = b"RuntimeError: HIP out of memory during earlier fallback\n"
    for code in ("BENCH_SESSION_TIMEOUT", "BENCH_ENGINE_TIMEOUT", "BENCH_CANCELLED"):
        classified_code, classified_msg = classify_engine_failure(
            code, "deadline expired", -9, oom_stderr
        )
        assert classified_code == code and classified_msg == "deadline expired"
        code_with_report, msg_with_report = classify_engine_failure(
            code, "deadline expired", -9, oom_stderr, ReportedFailure("kernel stalled", False)
        )
        assert code_with_report == code
        assert msg_with_report == "deadline expired; the engine's report says: kernel stalled"
    eof_code, _ = classify_engine_failure("BENCH_SESSION_EOF", "closed", 1, oom_stderr)
    assert eof_code == "BENCH_ENGINE_OUT_OF_MEMORY"


def test_should_refuse_live_step_safety_when_terminal_is_missing_forged_or_symlinked(
    tmp_path: Path,
) -> None:
    # Given: a sample directory and a BENCH_SESSION_TIMEOUT cause from the worker
    bundle = tmp_path / "bundle"
    sample_dir = bundle / "samples/sample-0"
    sample_dir.mkdir(parents=True)
    ctx = cast(MeasurementContext, SimpleNamespace(bundle=bundle))
    cause = BenchmarkError("BENCH_SESSION_TIMEOUT", "ordinary session deadline expired")
    invocation: JsonObject = {"stage": "calibration", "ordinal": 0}

    # When: invoking raise_step_safety_limit without session-terminal.json
    with pytest.raises(BenchmarkError, match="ordinary session deadline expired") as err_missing:
        raise_step_safety_limit(ctx, sample_dir, invocation, 60, cause)
    # Then: missing, symlinked, forged, failed-cleanup, and correctness records refuse cleanly
    assert err_missing.value is cause

    # And: symlinked session-terminal.json (dangling or live target) fails closed
    outside = tmp_path / "outside.json"
    terminal_path = sample_dir / "session-terminal.json"
    terminal_path.symlink_to(outside)
    for create_target in (False, True):
        if create_target:
            outside.write_text("{}", encoding="utf-8")
        with pytest.raises(BenchmarkError, match="must not be a symlink") as err_link:
            raise_step_safety_limit(ctx, sample_dir, invocation, 60, cause)
        assert err_link.value.code == "BENCH_FILE_SYMLINK"
    terminal_path.unlink()

    # And: forged non-timeout / non-failed / wrong-kind terminal records re-raise original cause
    base_terminal: JsonObject = {
        "kind": "session_terminal",
        "status": "failed",
        "code": "BENCH_SESSION_TIMEOUT",
        "descendant_cleanup_status": _TERMINATED_STATUS,
    }
    for forged in (
        {**base_terminal, "code": "BENCH_SESSION_EOF"},
        {**base_terminal, "status": "succeeded"},
        {**base_terminal, "kind": "error"},
    ):
        terminal_path.write_bytes(canonical_json_bytes(forged))
        with pytest.raises(BenchmarkError, match="ordinary session deadline expired") as err_forged:
            raise_step_safety_limit(ctx, sample_dir, invocation, 60, cause)
        assert err_forged.value is cause

    # And: cleanup_failed refuses with BENCH_DESCENDANT_CLEANUP; correctness stage re-raises cause
    terminal_path.write_bytes(
        canonical_json_bytes({**base_terminal, "descendant_cleanup_status": _FAILED_CLEANUP_STATUS})
    )
    with pytest.raises(BenchmarkError, match="did not reap all engine processes") as err_cleanup:
        raise_step_safety_limit(ctx, sample_dir, invocation, 60, cause)
    assert err_cleanup.value.code == "BENCH_DESCENDANT_CLEANUP"

    terminal_path.write_bytes(canonical_json_bytes(base_terminal))
    with pytest.raises(BenchmarkError, match="ordinary session deadline expired") as err_corr:
        raise_step_safety_limit(ctx, sample_dir, {"stage": "correctness", "ordinal": 0}, 60, cause)
    assert err_corr.value is cause

    # And: non-step-safety sample errors do not copy session-terminal.json to worker-response.json
    store = FileStore(tmp_path / "state")
    try:
        sample_bundle = store.create_directory(Path("non-step"))
        non_step_dir = store.create_directory(Path("non-step/samples/s0"))
        (non_step_dir / "session-terminal.json").write_bytes(canonical_json_bytes(base_terminal))
        fake_ctx = cast(
            MeasurementContext,
            SimpleNamespace(
                store=store,
                bundle=sample_bundle,
                cell=SimpleNamespace(timeout_seconds=30, operation="train"),
                deadline_ns=None,
                adaptive_context=None,
                worker=SimpleNamespace(
                    execute=lambda *_a, **_kw: (_ for _ in ()).throw(
                        BenchmarkError("BENCH_SESSION_EOF", "ordinary session ended")
                    )
                ),
            ),
        )
        with pytest.raises(BenchmarkError, match="ordinary session ended") as err_eof:
            _execute_sample(
                fake_ctx, Path("samples/s0"), non_step_dir, {"stage": "score"}, measure=True
            )
        assert err_eof.value.code == "BENCH_SESSION_EOF"
        assert not (non_step_dir / "worker-response.json").exists()
    finally:
        store.close()


def test_should_refuse_non_overrun_timeout_survivors_when_active_session_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Given: a failed ActiveSession whose engine tree still has surviving processes after stop
    closed: list[str] = []
    active = object.__new__(ActiveSession)
    active._terminal_status = None
    active._tracked = set()
    active._closed = False
    active._evidence = cast(
        SessionEvidenceWriter, SimpleNamespace(close=lambda: closed.append("evidence"))
    )
    active.pipe = cast(SessionPipe, SimpleNamespace(close=lambda: closed.append("pipe")))
    active.state = cast(SessionState, SimpleNamespace(finished=False))
    active.resources = cast(
        SessionResources,
        SimpleNamespace(
            process=SimpleNamespace(pid=999999, stdin=None, stdout=None, stderr=None),
            cleanup=SimpleNamespace(close=lambda: closed.append("cleanup")),
        ),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.supervision.worker_session.terminate_descendants",
        lambda *_a, **_kw: _FAILED_CLEANUP_STATUS,
    )

    # When: ActiveSession.fail handles BENCH_SESSION_TIMEOUT and processes survive the stop
    with pytest.raises(BenchmarkError, match="a person is needed") as err:
        active.fail(BenchmarkError("BENCH_SESSION_TIMEOUT", "ordinary session deadline expired"))

    # Then: surviving processes raise BENCH_DESCENDANT_CLEANUP and close resources once
    assert err.value.code == "BENCH_DESCENDANT_CLEANUP"
    assert closed == ["evidence", "pipe", "cleanup"]


def test_should_keep_locks_held_and_request_operator_when_step_cleanup_fails(
    tmp_path: Path,
) -> None:
    # Given: a sample whose step-safety stop failed to reap descendants under runner + machine locks
    bundle = tmp_path / "bundle"
    sample_dir = bundle / "samples/sample-0"
    sample_dir.mkdir(parents=True)
    (sample_dir / "session-terminal.json").write_bytes(
        canonical_json_bytes(
            {
                "kind": "session_terminal",
                "status": "failed",
                "code": "BENCH_SESSION_TIMEOUT",
                "descendant_cleanup_status": _FAILED_CLEANUP_STATUS,
            }
        )
    )
    ctx = cast(MeasurementContext, SimpleNamespace(bundle=bundle))
    cause = BenchmarkError("BENCH_SESSION_TIMEOUT", "ordinary session deadline expired")
    lock_path = tmp_path / "machine.lock"
    store = FileStore(tmp_path / "state")
    expected_held_locks = 2
    try:
        # When: raise_step_safety_limit unwinds through runner_authority and machine_lock
        with (
            pytest.raises(BenchmarkError, match="a person is needed") as err_cleanup,
            store.runner_authority(),
            machine_lock(lock_path),
        ):
            raise_step_safety_limit(ctx, sample_dir, {"stage": "score", "ordinal": 0}, 60, cause)
        assert err_cleanup.value.code == "BENCH_DESCENDANT_CLEANUP"

        # Then: both locks stay held in-process and stay operator-held even after fd release
        for phase in ("in_process", "after_fd_release"):
            if phase == "after_fd_release":
                assert release_operator_held_locks() == expected_held_locks
            with pytest.raises(BenchmarkError) as err_machine, machine_lock(lock_path):
                pass
            assert err_machine.value.code == "BENCH_MEASUREMENT_LOCK"
            with pytest.raises(BenchmarkError) as err_runner, store.runner_authority():
                pass
            assert err_runner.value.code == "BENCH_RUNNER_ACTIVE"
            if phase == "after_fd_release":
                assert "a person is needed" in str(err_machine.value)
                assert "a person is needed" in str(err_runner.value)
    finally:
        release_operator_held_locks()
        store.close()
