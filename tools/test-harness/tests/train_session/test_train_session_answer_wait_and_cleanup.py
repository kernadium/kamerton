"""Contract tests for configurable READY/FINISH answer wait limits and surviving-process holds."""

from __future__ import annotations

import json
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, require_object
from kamerton_benchmark.learning.route_cells import PlanPreparationOptions
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.storage.queue_authority import machine_lock, release_operator_held_locks
from kamerton_benchmark.storage.store import FileStore
from kamerton_benchmark.supervision.process_supervision import (
    CLEANUP_FAILED_STATUS,
    TERMINATED_DESCENDANTS_STATUS,
)
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.supervision.session_evidence import SessionEvidenceWriter
from kamerton_benchmark.supervision.session_io import SessionPipe
from kamerton_benchmark.supervision.worker import (
    _exchange_read_timeout,
    _fail_active_session,
)
from kamerton_benchmark.supervision.worker_session import ActiveSession, SessionResources
from kamerton_benchmark.time_budget.measurement_selection import (
    train_session_parameters,
    validate_selected_measurement_parameters,
)
from kamerton_benchmark.time_budget.time_budget_core import (
    DEFAULT_ANSWER_WAIT_LIMIT_SECONDS,
    MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS,
)
from kamerton_benchmark.train_session.parameters import TrainTimeBudget
from kamerton_benchmark.training_timing.plan_writer import (
    TrainingPlanOptions,
    training_measurement_parameters,
)
from meas_policy_test_support import synthetic_meas_normative

_ROOT = Path(__file__).resolve().parents[4]
_EXPECTED_DEFAULT_WAIT_S = 3600
_CUSTOM_HIGHER_WAIT_S = 5400
_CUSTOM_HIGHER_WAIT_MS = _CUSTOM_HIGHER_WAIT_S * 1000
_EXPECTED_READ_TIMEOUT_S = float(_CUSTOM_HIGHER_WAIT_S + 15)
_EXPECTED_FINISH_READ_TIMEOUT_S = float(_CUSTOM_HIGHER_WAIT_S + 15)
_SENTENCE_A = (
    "Loading from launch to READY has load_compile_budget_seconds (600 s / 10 min) per start; "
    "warm-up has warm_time_cap_seconds (600 s / 10 min) per start; hang limits are 300 s (5 min) "
    "for a multi-step training command, step_safety_limit_seconds (3,600 s / 60 min) for a single "
    "training step, and answer_wait_limit_seconds (3,600 s / 60 min) for FINISH; and each point "
    "attempt has a hard outer limit point_wall_time_limit_seconds (5,400 s / 90 min) from the "
    "point's first launch (starts finished before the limit keep their intervals; a start cut by "
    "the limit adds none because its answers were never checked)."
)
_SENTENCE_B = (
    "If the engine's processes do not exit after the stop, the harness keeps the locks, "
    "ends the run, and reports that a person is needed."
)


def _live_meas_policy() -> JsonObject:
    return require_object(
        json.loads((_ROOT / "spec/decisions/MEAS-001.json").read_bytes())["normative_value"],
        "MEAS normative_value",
    )


def _make_fake_active_for_fail(
    work_fd: int,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_status: str,
) -> ActiveSession:
    active = object.__new__(ActiveSession)
    active._terminal_status = None
    active._tracked = set()
    active._closed = False
    active._retained_stderr_bytes = 0
    active._evidence = cast(SessionEvidenceWriter, SimpleNamespace(close=lambda: None))
    active.pipe = cast(
        SessionPipe,
        SimpleNamespace(
            stderr=bytearray(b"engine crashed cleanly"),
            wait_terminal_exit=lambda _seconds: None,
            close=lambda: None,
        ),
    )
    active.state = cast(
        SessionState,
        SimpleNamespace(
            finished=False,
            completed_work=1,
            attempted_work=2,
            session_id="sess-test",
            request_sha256="a" * 64,
            source_binding={},
        ),
    )
    active.resources = cast(
        SessionResources,
        SimpleNamespace(
            work_fd=work_fd,
            process=SimpleNamespace(pid=999999, returncode=1, stdin=None, stdout=None, stderr=None),
            sampler=SimpleNamespace(finish=dict),
            memory=SimpleNamespace(finish=dict),
            cleanup=SimpleNamespace(close=lambda: None),
            answer_wait_limit_ms=_EXPECTED_DEFAULT_WAIT_S * 1000,
        ),
    )
    monkeypatch.setattr(
        "kamerton_benchmark.supervision.worker_session.terminate_descendants",
        lambda *_args, **_kwargs: cleanup_status,
    )
    return active


def test_should_record_answer_wait_and_surviving_process_sentences_when_checking_meas_001() -> None:
    # Given: the committed MEAS-001 policy and its ordinary_train_session_completed_work section.
    policy = _live_meas_policy()
    train_proc = require_object(policy["ordinary_train_session_completed_work"], "train")
    bounds = str(train_proc["bounds"])
    selected_budget = require_object(train_proc["selected_time_budget"], "selected_time_budget")
    # When: checking the verbatim owner sentences and the default answer wait limit.
    # Then: both exact sentences and the 3600 s default beside step_safety_limit_seconds exist.
    assert _SENTENCE_A in bounds
    assert _SENTENCE_B in bounds
    assert selected_budget["answer_wait_limit_seconds"] == _EXPECTED_DEFAULT_WAIT_S
    assert DEFAULT_ANSWER_WAIT_LIMIT_SECONDS == _EXPECTED_DEFAULT_WAIT_S


def test_should_accept_default_and_higher_answer_wait_limit_when_building_plans_and_sessions(
    tmp_path: Path,
) -> None:
    # Given: synthetic MEAS-001 and a plan raising answer_wait_limit_seconds for slow hosts.
    policy = synthetic_meas_normative()
    default_params = train_session_parameters(policy, train_cycle_length=2)
    options = TrainingPlanOptions(
        output_directory=tmp_path / "plans",
        binding=PlanPreparationOptions(
            route_selector=None,
            lock_path=tmp_path / "machine.lock",
            power_profile="performance",
        ),
        answer_wait_limit_seconds=_CUSTOM_HIGHER_WAIT_S,
    )
    # When: generating plan parameters and threading the raised limit through READY and FINISH.
    raised_params = training_measurement_parameters(policy, options, train_cycle_length=2)
    default_budget = TrainTimeBudget.from_parameters(default_params)
    raised_budget = TrainTimeBudget.from_parameters(raised_params)
    validate_selected_measurement_parameters(default_params, policy)
    validate_selected_measurement_parameters(raised_params, policy)

    captured: list[JsonObject] = []

    def fake_exchange(request: JsonObject) -> JsonObject:
        captured.append(request)
        if request.get("command") == "finish":
            return {"kind": "session_ack", "ordinary_completion": {"status": "succeeded"}}
        return {"kind": "session_ack"}

    declaration = SessionDeclaration(
        "work",
        "train",
        300,
        10,
        {},
        {},
        open_timeout_seconds=_CUSTOM_HIGHER_WAIT_S,
        answer_wait_limit_seconds=_CUSTOM_HIGHER_WAIT_S,
    )
    client = OrdinarySessionClient(fake_exchange, declaration, {}, tmp_path)
    client.finish(timeout_seconds=_CUSTOM_HIGHER_WAIT_S, allow_session_overrun=True)

    # Then: 3600 s default and 5400 s raised limit both validate and thread through READY/FINISH.
    assert default_budget.answer_wait_limit_seconds == _EXPECTED_DEFAULT_WAIT_S
    assert raised_budget.answer_wait_limit_seconds == _CUSTOM_HIGHER_WAIT_S
    assert captured[0]["timeout_milliseconds"] == _CUSTOM_HIGHER_WAIT_MS
    assert captured[0]["answer_wait_limit_milliseconds"] == _CUSTOM_HIGHER_WAIT_MS
    assert captured[1]["timeout_milliseconds"] == _CUSTOM_HIGHER_WAIT_MS
    assert (
        _exchange_read_timeout(captured[0]) == _EXPECTED_READ_TIMEOUT_S
        and _exchange_read_timeout(captured[1], answer_wait_limit_ms=_CUSTOM_HIGHER_WAIT_MS)
        == _EXPECTED_FINISH_READ_TIMEOUT_S
    )
    with pytest.raises(BenchmarkError, match="command timeout") as above_raised:
        OrdinarySessionClient(fake_exchange, declaration, {}, tmp_path).finish(
            timeout_seconds=_CUSTOM_HIGHER_WAIT_S + 1
        )
    assert above_raised.value.code == "BENCH_SCHEMA_TYPE"

    # And: out-of-range or undeclared silent overrides refuse fail-closed.
    for bad in (0, -1, MAXIMUM_ANSWER_WAIT_LIMIT_SECONDS + 1, True, "3600"):
        broken = deepcopy(default_params)
        require_object(broken["session_time_budget"], "budget")["answer_wait_limit_seconds"] = bad
        with pytest.raises(BenchmarkError, match="answer wait limit"):
            TrainTimeBudget.from_parameters(broken)
    silent = deepcopy(default_params)
    require_object(silent["session_time_budget"], "budget")["answer_wait_limit_seconds"] = (
        _CUSTOM_HIGHER_WAIT_S
    )
    with pytest.raises(BenchmarkError, match="answer_wait_limit_seconds") as err_silent:
        validate_selected_measurement_parameters(silent, policy)
    assert err_silent.value.code == "BENCH_MEAS_SELECTION"


def test_should_release_locks_on_unclean_exit_when_all_engine_processes_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: an unclean session exit where descendant stop kills and reaps every engine process.
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    lock_path = tmp_path / "machine.lock"
    store = FileStore(tmp_path / "state")
    work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        active = _make_fake_active_for_fail(work_fd, monkeypatch, TERMINATED_DESCENDANTS_STATUS)
        # When: ActiveSession.fail unwinds under runner_authority and machine_lock.
        with store.runner_authority(), machine_lock(lock_path):
            terminal = _fail_active_session(
                active, BenchmarkError("BENCH_SESSION_EOF", "engine exited uncleanly")
            )
        # Then: failure is recorded cleanly, no person-needed hold is raised, and locks release.
        assert terminal["kind"] == "session_terminal"
        assert terminal["code"] == "BENCH_SESSION_EOF"
        assert terminal["descendant_cleanup_status"] == TERMINATED_DESCENDANTS_STATUS
        assert "person is needed" not in str(terminal["message"])
        with store.runner_authority(), machine_lock(lock_path):
            pass
    finally:
        os.close(work_fd)
        store.close()


def test_should_keep_locks_and_report_person_needed_when_processes_survive_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: a stopped session where engine processes do not exit after stop.
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    lock_path = tmp_path / "machine.lock"
    store = FileStore(tmp_path / "state")
    work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        active = _make_fake_active_for_fail(work_fd, monkeypatch, CLEANUP_FAILED_STATUS)
        # When: _fail_active_session converts cleanup failure to BENCH_DESCENDANT_CLEANUP.
        response = _fail_active_session(
            active, BenchmarkError("BENCH_SESSION_EOF", "engine exited uncleanly")
        )
        assert response["kind"] == "error"
        assert response["code"] == "BENCH_DESCENDANT_CLEANUP"
        assert "a person is needed" in str(response["message"])
        with (
            pytest.raises(BenchmarkError, match="a person is needed") as err_hold,
            store.runner_authority(),
            machine_lock(lock_path),
        ):
            raise BenchmarkError(str(response["code"]), str(response["message"]))
        # Then: surviving processes keep locks held and refuse subsequent claimants.
        assert err_hold.value.code == "BENCH_DESCENDANT_CLEANUP"
        with pytest.raises(BenchmarkError) as err_machine, machine_lock(lock_path):
            pass
        assert err_machine.value.code == "BENCH_MEASUREMENT_LOCK"
        with pytest.raises(BenchmarkError) as err_runner, store.runner_authority():
            pass
        assert err_runner.value.code == "BENCH_RUNNER_ACTIVE"
    finally:
        release_operator_held_locks()
        os.close(work_fd)
        store.close()
