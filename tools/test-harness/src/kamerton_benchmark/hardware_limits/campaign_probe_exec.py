"""Single-rung execution, operator-stop detection, and crash-window reconciliation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from ..jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    read_regular_file,
    require_array,
    require_integer,
    require_object,
    sha256_bytes,
)
from .acquisition import Acquisition
from .bounded_command import (
    classify_terminal_failure_receipt,
    is_operator_stop_receipt,
    operator_stop_flag,
)
from .campaign_probe_setup import CampaignProbeOptions, ProbeRungSpec
from .campaign_probe_state import (
    TIMING_MARKER_FILENAME,
    VerifyRungFn,
    atomic_write_canonical_json,
    fresh_attempt_paths,
    verify_rung_evidence,
    write_receipt_once,
)
from .errors import AcquisitionError, ConfigurationError

type AcquireFn = Callable[[Acquisition, Path | None], JsonObject]


@dataclass(frozen=True, slots=True)
class ProbeRunEnv:
    """Immutable workspace and hooks shared across rung executions in one pass."""

    root: Path
    workspace: Path
    state_path: Path
    options: CampaignProbeOptions
    acquire_fn: AcquireFn
    verify_fn: VerifyRungFn


@dataclass(frozen=True, slots=True)
class _AttemptResult:
    status: Literal["succeeded", "failed", "interrupted"]
    exit_code: int
    reason: str | None
    report_sha: str | None
    receipt_sha: str | None


def _consume_active_slot(record: JsonObject) -> int:
    prior_retries = require_integer(record.get("retry_count", 0), 0, 1_000_000, "retry_count")
    active_is_retry = record.get("active_is_retry") is True
    for key in ("active_report_path", "active_receipt_path", "active_is_retry", "pending_is_retry"):
        record.pop(key, None)
    return prior_retries + (1 if active_is_retry else 0)


def _adopt_running_failure(
    record: JsonObject, receipt_path: Path, exit_code: int, reason: str
) -> Literal["failed"]:
    failed_receipts = (
        list(require_array(record["failed_receipt_paths"], "failed_receipt_paths"))
        if "failed_receipt_paths" in record
        else []
    )
    if str(receipt_path) not in failed_receipts:
        failed_receipts.append(str(receipt_path))
    record.update(
        status="failed",
        retry_count=_consume_active_slot(record),
        exit_code=exit_code,
        reason=reason,
        receipt_path=str(receipt_path),
        failed_receipt_paths=failed_receipts,
        adopted_from_running=True,
    )
    return "failed"


def _adopt_running_success(
    record: JsonObject, report_path: Path, receipt_path: Path
) -> Literal["succeeded"]:
    record.update(
        status="succeeded",
        retry_count=_consume_active_slot(record),
        report_path=str(report_path),
        report_sha256=sha256_bytes(read_regular_file(report_path)),
        receipt_path=str(receipt_path),
        receipt_sha256=sha256_bytes(read_regular_file(receipt_path)),
        adopted_from_running=True,
    )
    return "succeeded"


def _load_active_receipt(record: JsonObject) -> tuple[Path, JsonObject] | None:
    raw_receipt = record.get("active_receipt_path")
    if not isinstance(raw_receipt, str):
        return None
    receipt_path = Path(raw_receipt)
    if receipt_path.is_symlink() or not receipt_path.is_file():
        return None
    try:
        receipt = load_json(receipt_path, "active probe receipt", canonical=True)
    except BenchmarkError:
        return None
    return None if is_operator_stop_receipt(receipt) else (receipt_path, receipt)


def _try_adopt_running_rung(
    root: Path,
    record: JsonObject,
    spec: ProbeRungSpec,
    verify_fn: VerifyRungFn,
) -> Literal["succeeded", "failed"] | None:
    loaded = _load_active_receipt(record)
    if loaded is None:
        return None
    receipt_path, receipt = loaded
    if receipt.get("status") == "success":
        raw_report = record.get("active_report_path")
        if receipt.get("exit_code") != 0 or not isinstance(raw_report, str):
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT",
                f"active success receipt for {spec.rung_id} is malformed or lacks report path",
            )
        report_path = Path(raw_report)
        if report_path.is_symlink() or not report_path.is_file():
            raise BenchmarkError(
                "BENCH_HARDWARE_LIMIT",
                f"active success receipt for {spec.rung_id} lacks regular report: {report_path}",
            )
        verify_rung_evidence(root, spec.expectation, report_path, receipt_path, verify_fn=verify_fn)
        return _adopt_running_success(record, report_path, receipt_path)
    classified = classify_terminal_failure_receipt(receipt)
    if classified is not None:
        return _adopt_running_failure(record, receipt_path, classified[0], classified[1])
    return None


def reconcile_running_rungs(
    root: Path,
    state: JsonObject,
    planned: list[ProbeRungSpec],
    verify_fn: VerifyRungFn,
) -> tuple[list[str], list[str]]:
    """Adopt terminal crash-window receipts (success or failure); replay only incomplete ones."""
    rungs = require_object(state["rungs"], "rungs")
    adopted: list[str] = []
    interrupted_recovered: list[str] = []
    for spec in planned:
        if spec.rung_id not in rungs:
            continue
        record = require_object(rungs[spec.rung_id], spec.rung_id)
        if record.get("status") != "running":
            continue
        if _try_adopt_running_rung(root, record, spec, verify_fn) is not None:
            adopted.append(spec.rung_id)
            continue
        active_is_retry = record.get("active_is_retry") is True
        history = cast(list[JsonValue], record.setdefault("interrupted_attempts", []))
        history.append(
            {
                "attempt": record.get("attempts"),
                "is_retry": active_is_retry,
                "reason": "incomplete_running_attempt",
                "report_path": record.get("active_report_path"),
                "receipt_path": record.get("active_receipt_path"),
            }
        )
        for key in ("active_report_path", "active_receipt_path", "active_is_retry"):
            record.pop(key, None)
        record["status"] = "interrupted"
        record["pending_is_retry"] = active_is_retry
        interrupted_recovered.append(spec.rung_id)
    return adopted, interrupted_recovered


def _verify_completed_receipt(
    env: ProbeRunEnv,
    spec: ProbeRungSpec,
    paths: tuple[Path, Path],
    receipt: JsonObject,
    stopped: Callable[[], bool],
) -> _AttemptResult:
    report_path, receipt_path = paths
    receipt_sha = write_receipt_once(receipt_path, receipt)
    if is_operator_stop_receipt(receipt):
        return _AttemptResult("interrupted", 130, "operator_stop", None, receipt_sha)
    if (
        receipt.get("status") == "success"
        and receipt.get("exit_code") == 0
        and report_path.is_file()
    ):
        try:
            verify_rung_evidence(
                env.root, spec.expectation, report_path, receipt_path, verify_fn=env.verify_fn
            )
        except BenchmarkError as error:
            return _AttemptResult("failed", 1, str(error), None, receipt_sha)
        report_sha = sha256_bytes(read_regular_file(report_path))
        return _AttemptResult("succeeded", 0, None, report_sha, receipt_sha)
    if stopped() and receipt.get("outcome") in {None, "cancelled", "interrupted"}:
        return _AttemptResult("interrupted", 130, "operator_stop", None, receipt_sha)
    classified = classify_terminal_failure_receipt(receipt)
    if classified is not None:
        return _AttemptResult("failed", classified[0], classified[1], None, receipt_sha)
    raw_exit = receipt.get("exit_code")
    exit_code = raw_exit if type(raw_exit) is int else 1
    return _AttemptResult("failed", exit_code, "unrecognized_probe_receipt", None, receipt_sha)


def _result_from_acquisition_error(
    receipt_path: Path, error: AcquisitionError, stopped: Callable[[], bool]
) -> _AttemptResult:
    receipt_sha = write_receipt_once(receipt_path, error.receipt)
    if is_operator_stop_receipt(error.receipt) or (
        stopped() and error.receipt.get("outcome") in {None, "cancelled", "interrupted"}
    ):
        return _AttemptResult("interrupted", 130, "operator_stop", None, receipt_sha)
    classified = classify_terminal_failure_receipt(error.receipt)
    if classified is not None:
        return _AttemptResult("failed", classified[0], classified[1], None, receipt_sha)
    raw_exit = error.receipt.get("exit_code")
    code = raw_exit if type(raw_exit) is int else 1
    return _AttemptResult("failed", code, str(error), None, receipt_sha)


def _invoke_and_verify(
    env: ProbeRunEnv,
    spec: ProbeRungSpec,
    paths: tuple[Path, Path],
    stopped: Callable[[], bool],
) -> _AttemptResult:
    assert spec.executable is not None
    report_path, receipt_path = paths
    timing_marker = env.workspace / TIMING_MARKER_FILENAME
    try:
        plan = Acquisition(
            repository_root=env.root,
            executable=spec.executable,
            report=report_path,
            native_arguments=spec.native_arguments,
            target=spec.target,
            common_lock=env.options.common_lock,
            timing_marker=timing_marker,
            gpu_pci_bus_id=spec.gpu_pci_bus_id,
        )
        if stopped():
            return _AttemptResult("interrupted", 130, "operator_stop", None, None)
        receipt = env.acquire_fn(plan, env.options.gpu_lock if spec.target == "gpu" else None)
    except KeyboardInterrupt:
        return _AttemptResult("interrupted", 130, "operator_stop", None, None)
    except AcquisitionError as error:
        return _result_from_acquisition_error(receipt_path, error, stopped)
    except (BenchmarkError, ConfigurationError, OSError, ValueError) as error:
        if (
            stopped()
            or (isinstance(error, BenchmarkError) and error.code == "BENCH_CANCELLED")
            or "cancelled before launch" in str(error).casefold()
        ):
            return _AttemptResult("interrupted", 130, "operator_stop", None, None)
        refusal: JsonObject = {
            "status": "usage_or_configuration_error",
            "exit_code": 2,
            "reason": str(error),
            "publication_eligible": False,
            "outcome": "not_started",
        }
        receipt_sha = write_receipt_once(receipt_path, refusal)
        return _AttemptResult("failed", 2, str(error), None, receipt_sha)
    return _verify_completed_receipt(env, spec, paths, receipt, stopped)


@dataclass(frozen=True, slots=True)
class _RungAttemptMeta:
    attempt_number: int
    prior_retries: int
    is_retry: bool
    report_path: Path
    receipt_path: Path
    interrupted_history: list[JsonValue]
    failed_receipts: list[JsonValue]


def _persist_rung_result(
    env: ProbeRunEnv,
    state: JsonObject,
    spec: ProbeRungSpec,
    meta: _RungAttemptMeta,
    result: _AttemptResult,
) -> Literal["succeeded", "failed", "interrupted"]:
    rungs = require_object(state["rungs"], "rungs")
    if result.status == "interrupted":
        meta.interrupted_history.append(
            {
                "attempt": meta.attempt_number,
                "is_retry": meta.is_retry,
                "reason": result.reason or "operator_stop",
                "report_path": str(meta.report_path),
                "receipt_path": str(meta.receipt_path) if result.receipt_sha is not None else None,
            }
        )
        rungs[spec.rung_id] = {
            "rung_id": spec.rung_id,
            "device": spec.device,
            "target": spec.target,
            "tag": spec.tag,
            "status": "interrupted",
            "attempts": meta.attempt_number,
            "retry_count": meta.prior_retries,
            "pending_is_retry": meta.is_retry,
            "interrupted_attempts": meta.interrupted_history,
            **({"failed_receipt_paths": meta.failed_receipts} if meta.failed_receipts else {}),
        }
        atomic_write_canonical_json(env.state_path, state)
        return "interrupted"

    base: JsonObject = {
        "rung_id": spec.rung_id,
        "device": spec.device,
        "target": spec.target,
        "tag": spec.tag,
        "attempts": meta.attempt_number,
        "retry_count": meta.prior_retries + (1 if meta.is_retry else 0),
        **({"interrupted_attempts": meta.interrupted_history} if meta.interrupted_history else {}),
    }
    if result.status == "succeeded" and result.report_sha is not None and result.receipt_sha:
        rungs[spec.rung_id] = {
            **base,
            **({"failed_receipt_paths": meta.failed_receipts} if meta.failed_receipts else {}),
            "status": "succeeded",
            "report_path": str(meta.report_path),
            "report_sha256": result.report_sha,
            "receipt_path": str(meta.receipt_path),
            "receipt_sha256": result.receipt_sha,
        }
    else:
        meta.failed_receipts.append(str(meta.receipt_path))
        rungs[spec.rung_id] = {
            **base,
            "status": "failed",
            "exit_code": result.exit_code,
            "reason": result.reason or "probe_failed",
            "receipt_path": str(meta.receipt_path),
            "failed_receipt_paths": meta.failed_receipts,
        }
    atomic_write_canonical_json(env.state_path, state)
    return result.status


def execute_one_rung(
    env: ProbeRunEnv,
    state: JsonObject,
    spec: ProbeRungSpec,
    *,
    is_retry: bool,
    stopped: Callable[[], bool],
) -> Literal["succeeded", "failed", "interrupted"]:
    """Persist running state, execute one rung, and durably record success/failure/stop."""
    rungs = require_object(state["rungs"], "rungs")
    prior = require_object(rungs[spec.rung_id], spec.rung_id) if spec.rung_id in rungs else {}
    prior_attempts = (
        require_integer(prior["attempts"], 0, 1_000_000, "attempts") if "attempts" in prior else 0
    )
    prior_retries = (
        require_integer(prior["retry_count"], 0, 1_000_000, "retry_count")
        if "retry_count" in prior
        else 0
    )
    attempt_number = prior_attempts + 1
    report_path, receipt_path = fresh_attempt_paths(env.workspace, spec.rung_id, attempt_number)
    interrupted_history = (
        list(require_array(prior["interrupted_attempts"], "interrupted_attempts"))
        if "interrupted_attempts" in prior
        else []
    )
    failed_receipts = (
        list(require_array(prior["failed_receipt_paths"], "failed_receipt_paths"))
        if "failed_receipt_paths" in prior
        else []
    )
    extra_history: JsonObject = {
        **({"interrupted_attempts": interrupted_history} if interrupted_history else {}),
        **({"failed_receipt_paths": failed_receipts} if failed_receipts else {}),
    }
    rungs[spec.rung_id] = {
        "rung_id": spec.rung_id,
        "device": spec.device,
        "target": spec.target,
        "tag": spec.tag,
        "status": "running",
        "attempts": attempt_number,
        "retry_count": prior_retries,
        "active_is_retry": is_retry,
        "active_report_path": str(report_path),
        "active_receipt_path": str(receipt_path),
        **extra_history,
    }
    atomic_write_canonical_json(env.state_path, state)
    meta = _RungAttemptMeta(
        attempt_number=attempt_number,
        prior_retries=prior_retries,
        is_retry=is_retry,
        report_path=report_path,
        receipt_path=receipt_path,
        interrupted_history=interrupted_history,
        failed_receipts=failed_receipts,
    )
    result = _invoke_and_verify(env, spec, (report_path, receipt_path), stopped)
    return _persist_rung_result(env, state, spec, meta, result)


__all__ = [
    "AcquireFn",
    "ProbeRunEnv",
    "execute_one_rung",
    "is_operator_stop_receipt",
    "operator_stop_flag",
    "reconcile_running_rungs",
]
