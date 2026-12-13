"""Exit-evidence classification, session EOF status preservation, and reference-check guards."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from kamerton_benchmark.jsonio import BenchmarkError, JsonObject, canonical_json_bytes
from kamerton_benchmark.machine.measurement_memory_observer import MemorySampler
from kamerton_benchmark.measurement.measurement_work import require_successful_completion
from kamerton_benchmark.ordinary.ordinary_session import SessionState
from kamerton_benchmark.publication.public_rows.prior_attempt import public_prior_attempt_cause
from kamerton_benchmark.publication.wall_observation import ObservedSessionError
from kamerton_benchmark.results.point_retries import (
    RETRY_TRIGGER_CRASH,
    RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED,
    RETRY_TRIGGER_NOT_STEADY,
    ExitEvidence,
    classify_retry_trigger,
)
from kamerton_benchmark.streams import write_stream_record
from kamerton_benchmark.supervision import worker_session as worker_session_mod
from kamerton_benchmark.supervision.process_supervision import TERMINATED_DESCENDANTS_STATUS
from kamerton_benchmark.supervision.session_client import OrdinarySessionClient, SessionDeclaration
from kamerton_benchmark.supervision.session_evidence import SessionEvidenceWriter
from kamerton_benchmark.supervision.session_io import SessionPipe
from kamerton_benchmark.supervision.worker_session import ActiveSession, SessionResources
from kamerton_canonical.runner.protocol.producer_records import producer_document
from kamerton_canonical.runner.protocol.report_records import (
    EngineReport,
    ProtocolError,
    ReportContractError,
    ReportExitCode,
    ReportStatus,
    deserialize_report,
    freeze_protocol_json_object,
    serialize_report,
)
from kamerton_canonical.runner.protocol.request_records import RequestedExecution

_EXIT_NONFINITE = 3
_EXIT_SIGKILL = -9
_EXIT_SIGTERM = -15


def _write_verified_stderr(directory: Path, payload: bytes) -> JsonObject:
    directory.mkdir(parents=True, exist_ok=True)
    dir_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        return write_stream_record(dir_fd, payload)
    finally:
        os.close(dir_fd)


def _write_canonical_failed_report(
    directory: Path,
    message: str,
    *,
    status: ReportStatus = "failed",
    exit_code: ReportExitCode = 1,
) -> bytes:
    """Publish a real canonical protocol failure report via the shared report serializer."""
    execution = RequestedExecution(
        engine_id="rust_educational",
        backend_id="cpu_scalar",
        provider_id="project_owned_scalar",
        configuration_id="rust_educational_cpu_scalar_fp32",
        target_id="cpu",
        device_id="host_cpu",
        master_dtype="fp32",
        compute_dtype="fp32",
        accumulation_dtype="fp32",
        storage_dtype="fp32",
        materialization_permission="forbid",
    )
    report = EngineReport(
        contract_id="kamerton:engine_protocol:1.0",
        request_id="request-failure-control",
        request_sha256="a" * 64,
        verb="forward",
        status=status,
        exit_code=exit_code,
        requested_execution=execution,
        resolved_execution=execution,
        inputs=(),
        outputs=(),
        refusal=None,
        error=ProtocolError(reason_code=status, message=message),
        capabilities=None,
        provenance=freeze_protocol_json_object(
            {
                "snapshots": [],
                "train_steps": [],
                "selftest": None,
                "update_evidence": None,
                "source_state_configuration_sha256": None,
            }
        ),
    )
    payload = serialize_report(report)
    producer_document(payload)
    outputs = directory / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "report.json").write_bytes(payload)
    return payload


def _write_noncanonical_report(directory: Path, document: JsonObject) -> bytes:
    payload = canonical_json_bytes(document)
    outputs = directory / "outputs"
    outputs.mkdir(parents=True, exist_ok=True)
    (outputs / "report.json").write_bytes(payload)
    return payload


def _assert_completion_cases(
    cases: tuple[tuple[JsonObject, Path | None, str, str | None], ...],
) -> None:
    for response, work_dir, expected_code, expected_trigger in cases:
        with pytest.raises(BenchmarkError) as caught:
            require_successful_completion(response, work_dir=work_dir)
        assert caught.value.code == expected_code
        assert (
            classify_retry_trigger(
                None,
                error_code=caught.value.code,
                error_message=str(caught.value),
                exit_evidence=ExitEvidence(
                    caught.value.exit_status, caught.value.has_valid_failed_report
                ),
            )
            == expected_trigger
        )


def test_should_classify_crash_retries_when_engine_exits_unconfirmed(tmp_path: Path) -> None:
    # Given: signal exits and exit 1 without a canonical protocol failed report.
    mismatched_exit_dir = tmp_path / "mismatched-exit-canonical"
    _write_canonical_failed_report(
        mismatched_exit_dir, "non-finite loss", status="non_finite", exit_code=3
    )
    three_field_dir = tmp_path / "three-field-incomplete"
    three_field_bytes = _write_noncanonical_report(
        three_field_dir,
        {"status": "failed", "exit_code": 1, "error": {"message": "partial json report"}},
    )
    with pytest.raises(ReportContractError):
        deserialize_report(three_field_bytes)
    running_oom_dir = tmp_path / "invalid-running-oom"
    _write_noncanonical_report(
        running_oom_dir,
        {"status": "running", "exit_code": 1, "error": {"message": "out of memory in prose"}},
    )
    no_report_dir = tmp_path / "no-report-exit1"
    no_report_dir.mkdir()
    # When: evaluating signal exits and unconfirmed exit-1 failures through completion checks.
    # Then: every genuine signal or unconfirmed exit-1 failure retries as a crash.
    _assert_completion_cases(
        (
            (
                {"status": "failed", "exit_code": 139},
                None,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 137},
                None,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 134},
                None,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            ({"status": "failed", "exit_code": -6}, None, "BENCH_ENGINE_EXIT", RETRY_TRIGGER_CRASH),
            ({"status": "failed", "exit_code": -9}, None, "BENCH_ENGINE_EXIT", RETRY_TRIGGER_CRASH),
            (
                {"status": "failed", "exit_code": -11},
                None,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 1},
                no_report_dir,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 1},
                three_field_dir,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 1},
                running_oom_dir,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
            (
                {"status": "failed", "exit_code": 1},
                mismatched_exit_dir,
                "BENCH_ENGINE_EXIT",
                RETRY_TRIGGER_CRASH,
            ),
        )
    )


def test_should_skip_crash_retry_when_exits_are_canonical_protocol_or_oom(tmp_path: Path) -> None:
    # Given: canonical failed reports, protocol exits 2..5, non-signal exits, and OOM evidence.
    oom_dir = tmp_path / "oom-stderr"
    oom_stderr = _write_verified_stderr(oom_dir, b"hipErrorOutOfMemory: allocation failed\n")
    tampered_dir = tmp_path / "tampered-stderr"
    tampered_stderr = dict(_write_verified_stderr(tampered_dir, b"hipErrorOutOfMemory\n"))
    tampered_stderr["sha256"] = "0" * 64
    report_oom_dir = tmp_path / "report-oom"
    _write_canonical_failed_report(report_oom_dir, "allocator failed: out of memory on device")
    report_op_dir = tmp_path / "report-op-fail"
    _write_canonical_failed_report(report_op_dir, "invalid tensor shape for operation")
    prose_exit_dir = tmp_path / "prose-exit-139"
    _write_canonical_failed_report(prose_exit_dir, "child died (exit status 139)")
    # When: evaluating canonical reports, protocol exits, OOM evidence, and tampered stderr.
    _assert_completion_cases(
        (
            ({"status": "failed", "exit_code": 1}, report_op_dir, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 2}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 3}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 4}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 5}, None, "BENCH_ENGINE_UNSUPPORTED", None),
            ({"status": "failed", "exit_code": 128}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 200}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": 255}, None, "BENCH_ENGINE_EXIT", None),
            ({"status": "failed", "exit_code": None}, prose_exit_dir, "BENCH_ENGINE_EXIT", None),
            (
                {"status": "failed", "exit_code": 1, "stderr": oom_stderr},
                oom_dir,
                "BENCH_ENGINE_OUT_OF_MEMORY",
                None,
            ),
            (
                {"status": "failed", "exit_code": 1},
                report_oom_dir,
                "BENCH_ENGINE_OUT_OF_MEMORY",
                None,
            ),
        )
    )
    with pytest.raises(BenchmarkError) as tampered_err:
        require_successful_completion(
            {"status": "failed", "exit_code": 1, "stderr": tampered_stderr}, work_dir=tampered_dir
        )
    # Then: non-crash exits do not retry and tampered stderr fails closed without retrying.
    assert tampered_err.value.code != "BENCH_ENGINE_OUT_OF_MEMORY"
    assert (
        classify_retry_trigger(
            None,
            error_code=tampered_err.value.code,
            error_message=str(tampered_err.value),
            exit_evidence=ExitEvidence(
                tampered_err.value.exit_status, tampered_err.value.has_valid_failed_report
            ),
        )
        is None
    )


def _build_eof_active_session(work_fd: int, process: object) -> ActiveSession:
    active = object.__new__(ActiveSession)
    active._terminal_status = None
    active._tracked = {int(getattr(process, "pid", 4242))}
    active._closed = False
    active._retained_stderr_bytes = 0
    active._evidence = cast(SessionEvidenceWriter, SimpleNamespace(close=lambda: None))
    active.pipe = cast(
        SessionPipe,
        SimpleNamespace(
            stderr=bytearray(),
            wait_terminal_exit=lambda _timeout: None,
            close=lambda: None,
        ),
    )
    active.state = SessionState.for_request(
        canonical_json_bytes({"verb": "forward", "work_count": 1}),
        "a" * 32,
        {"engine": "fake"},
        1,
    )
    active.resources = cast(
        SessionResources,
        SimpleNamespace(
            work_fd=work_fd,
            process=process,
            exec_status=None,
            sampler=SimpleNamespace(owned_root_reaped=lambda: None, finish=lambda: None),
            memory=MemorySampler(observe_graphics=False),
            cleanup=SimpleNamespace(close=lambda: None),
        ),
    )
    return active


def _run_real_session_eof(
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    returncode: int | None,
    cleanup_returncode: int | None = None,
) -> tuple[BenchmarkError, JsonObject]:
    work_dir.mkdir(parents=True, exist_ok=True)
    work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    process = SimpleNamespace(pid=4242, returncode=returncode, stdin=None, stdout=None, stderr=None)

    def fake_terminate(*_args: object, **_kwargs: object) -> str:
        if process.returncode is None and cleanup_returncode is not None:
            process.returncode = cleanup_returncode
        return TERMINATED_DESCENDANTS_STATUS

    try:
        active = _build_eof_active_session(work_fd, process)
        monkeypatch.setattr(worker_session_mod, "terminate_descendants", fake_terminate)
        terminal = active.fail(
            BenchmarkError("BENCH_SESSION_EOF", "engine exited/closed output before ack")
        )
    finally:
        os.close(work_fd)
    decl = SessionDeclaration("sample", "forward", 60, 1, {}, {})
    with pytest.raises(BenchmarkError) as raised:
        OrdinarySessionClient(lambda _req: terminal, decl, {}, work_dir.parent)
    return raised.value, terminal


def _retry_for_error(error: BenchmarkError, *, valid_report: bool | None = None) -> str | None:
    has_report = error.has_valid_failed_report if valid_report is None else valid_report
    return classify_retry_trigger(
        None,
        error_code=error.code,
        error_message=str(error),
        exit_evidence=ExitEvidence(error.exit_status, has_report),
    )


def test_should_preserve_exit_status_and_signal_causes_when_real_session_hits_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Given: real ActiveSession EOF scenarios across exit codes, cleanup SIGTERM, and reports.
    # When: failing each active session and invoking OrdinarySessionClient.
    exit3_err, exit3_term = _run_real_session_eof(
        tmp_path / "eof-exit3/sample", monkeypatch, returncode=3
    )
    sigkill_err, sigkill_term = _run_real_session_eof(
        tmp_path / "eof-sigkill/sample", monkeypatch, returncode=-9
    )
    alive_err, alive_term = _run_real_session_eof(
        tmp_path / "eof-alive-cleanup/sample",
        monkeypatch,
        returncode=None,
        cleanup_returncode=_EXIT_SIGTERM,
    )
    valid_exit1_dir = tmp_path / "eof-valid-exit1/sample"
    _write_canonical_failed_report(valid_exit1_dir, "operation failed cleanly")
    valid_exit1_err, _ = _run_real_session_eof(valid_exit1_dir, monkeypatch, returncode=1)
    bad_exit1_dir = tmp_path / "eof-bad-exit1/sample"
    _write_noncanonical_report(
        bad_exit1_dir,
        {"status": "failed", "exit_code": 1, "error": {"message": "incomplete three-field json"}},
    )
    bad_exit1_err, _ = _run_real_session_eof(bad_exit1_dir, monkeypatch, returncode=1)
    # Then: exit 3, valid canonical exit-1, and cleanup SIGTERM never retry;
    # SIGKILL and bad exit 1 do.
    assert exit3_err.code == "BENCH_SESSION_EOF" and exit3_err.exit_status == _EXIT_NONFINITE
    assert exit3_term["cleanup_exit_code"] is None and _retry_for_error(exit3_err) is None
    assert sigkill_err.code == "BENCH_SESSION_EOF" and sigkill_err.exit_status == _EXIT_SIGKILL
    assert sigkill_term["cleanup_exit_code"] is None
    assert _retry_for_error(sigkill_err) == RETRY_TRIGGER_CRASH
    assert alive_err.code == "BENCH_SESSION_EOF" and alive_err.exit_status is None
    assert alive_term["exit_code"] is None and alive_term["cleanup_exit_code"] == _EXIT_SIGTERM
    assert _retry_for_error(alive_err) is None
    assert (
        valid_exit1_err.has_valid_failed_report is True
        and _retry_for_error(valid_exit1_err) is None
    )
    assert bad_exit1_err.has_valid_failed_report is False
    assert _retry_for_error(bad_exit1_err) == RETRY_TRIGGER_CRASH
    wrapped = ObservedSessionError(exit3_err, [], [])
    assert wrapped.exit_status == _EXIT_NONFINITE and wrapped.has_valid_failed_report is False
    assert (
        public_prior_attempt_cause(
            RETRY_TRIGGER_CRASH, {"error_code": sigkill_err.code, "exit_status": -9}
        )
        == "stopped by signal 9"
    )
    assert "signal 15" not in public_prior_attempt_cause(
        RETRY_TRIGGER_CRASH, {"error_code": alive_err.code, "exit_status": alive_err.exit_status}
    )
    assert (
        public_prior_attempt_cause(
            RETRY_TRIGGER_CRASH, {"error_code": "BENCH_ENGINE_EXIT", "exit_status": -6}
        )
        == "stopped by signal 6"
    )
    assert (
        public_prior_attempt_cause(
            RETRY_TRIGGER_CRASH, {"error_code": "BENCH_ENGINE_EXIT", "exit_status": 139}
        )
        == "stopped by signal 11"
    )
    assert (
        public_prior_attempt_cause(
            RETRY_TRIGGER_CRASH, {"error_code": "BENCH_ENGINE_EXIT", "exit_status": 1}
        )
        == "engine exited with status 1"
    )
    assert (
        public_prior_attempt_cause(
            RETRY_TRIGGER_CRASH,
            {"error_code": "BENCH_ENGINE_EXIT", "error_message": "child died (exit status 139)"},
        )
        == "engine exited before completing work"
    )


def test_should_isolate_cleanup_sigterm_when_real_subprocess_closes_stdout(tmp_path: Path) -> None:
    # Given: a real child process that closes stdout while remaining alive until cleanup SIGTERM.
    work_dir = tmp_path / "real-alive/sample"
    work_dir.mkdir(parents=True)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import os, time; os.close(1); time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    # When: waiting for stdout EOF and failing the active session so cleanup sends SIGTERM.
    try:
        assert proc.stdout is not None and proc.stdout.read() == b""
        active = _build_eof_active_session(work_fd, proc)
        terminal = active.fail(
            BenchmarkError("BENCH_SESSION_EOF", "engine exited/closed output before ack")
        )
    finally:
        os.close(work_fd)
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    # Then: native exit stays None while supervisor SIGTERM stays isolated in cleanup_exit_code.
    assert terminal["exit_code"] is None
    assert terminal["cleanup_exit_code"] == _EXIT_SIGTERM
    decl = SessionDeclaration("sample", "forward", 60, 1, {}, {})
    with pytest.raises(BenchmarkError) as raised:
        OrdinarySessionClient(lambda _req: terminal, decl, {}, work_dir.parent)
    assert raised.value.exit_status is None
    assert _retry_for_error(raised.value, valid_report=False) is None


def test_should_trigger_busy_retry_when_fitness_or_lock_contention_occurs() -> None:
    # Given: every real fitness busy complaint string and both contention vs non-contention locks.
    producer_reasons = (
        "fitness_cpu_busy_exceeded",
        "fitness_busy_percent_exceeded",
        "fitness_competing_accelerator_processes_exceeded",
        "fitness_load_exceeded",
    )
    # When: classifying retry triggers for fitness busy reasons and lock refusals.
    # Then: only real fitness busy strings and contention locks trigger busy-machine retries.
    for token in producer_reasons:
        assert (
            classify_retry_trigger({"reason": f"inference_numerics_not_verified; {token}"})
            == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
        )
    assert (
        classify_retry_trigger(
            None,
            error_code="BENCH_MEASUREMENT_LOCK",
            error_message="shared execution resource is locked",
        )
        == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    )
    assert (
        classify_retry_trigger(
            None, error_code="BENCH_MEAS_FITNESS", error_message="cpu_busy_exceeded"
        )
        == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    )
    assert (
        classify_retry_trigger(
            None, error_code="BENCH_MEAS_FITNESS", error_message="cpu_busy_unassessable"
        )
        == RETRY_TRIGGER_MACHINE_STATE_CHECK_FAILED
    )
    for bad_code, bad_msg in (
        ("BENCH_MEASUREMENT_LOCK", "lock lost"),
        ("BENCH_MEASUREMENT_LOCK", "the machine lock needs an absolute path"),
        ("BENCH_MEASUREMENT_LOCK", None),
        ("BENCH_MEAS_FITNESS", "lock_identity_invalid"),
        ("BENCH_MEAS_FITNESS", "lock_identity_changed"),
        ("BENCH_MEAS_FITNESS", "gpu_applicability_changed"),
        ("BENCH_MEAS_FITNESS", "gpu_device_changed"),
    ):
        assert classify_retry_trigger(None, error_code=bad_code, error_message=bad_msg) is None


def test_should_block_noisy_retries_when_reference_checks_or_errors_fail() -> None:
    # Given: an unsteady / outside-band / unsettled report paired with reference or error failures.
    noisy_report: JsonObject = {
        "precision": {"satisfies_precision_rule": False, "all_estimates_positive": True},
        "scaling_check": {"status": "below_band"},
        "reason": "inference_numerics_not_verified; warmup_unsettled",
    }
    # When: classifying retry triggers across reference outcomes and error codes.
    # Then: only within-tolerance reference checks retry while failures and errors return None.
    for outcome in ("not_assessed", "no_evidence", "outside_tolerance", "failed"):
        assert classify_retry_trigger(noisy_report, reference_check={"outcome": outcome}) is None
    assert (
        classify_retry_trigger(noisy_report, reference_check={"outcome": "within_tolerance"})
        == RETRY_TRIGGER_NOT_STEADY
    )
    for ref_code in (
        "BENCH_REFERENCE_OUTSIDE_TOLERANCE",
        "BENCH_REFERENCE_NOT_ASSESSED",
        "BENCH_REFERENCE_NO_EVIDENCE",
        "BENCH_REFERENCE_WEIGHTS",
        "BENCH_REFERENCE_PROFILE",
        "BENCH_REFERENCE_CHECK",
        "BENCH_REFERENCE_ANSWER",
    ):
        assert classify_retry_trigger(noisy_report, error_code=ref_code) is None
    for err_code in (
        "BENCH_UNKNOWN_FAILURE",
        "BENCH_TRAIN_STATE",
        "BENCH_SESSION_REPLAY",
        "BENCH_TRAINING_REPORT",
    ):
        assert classify_retry_trigger(noisy_report, error_code=err_code) is None
