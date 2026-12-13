"""Verify ordinary worker completion responses and classify engine failures."""

from __future__ import annotations

import os
from pathlib import Path

from ..jsonio import BenchmarkError, JsonObject
from ..streams import MAXIMUM_STREAM_BYTES, verify_stream_record
from .engine_failure import (
    ReportedFailure,
    classify_engine_failure,
    inspect_reported_failure,
)


def _read_response_stderr(response: JsonObject, work_dir: Path | None) -> bytes:
    raw = response.get("stderr")
    if isinstance(raw, str):
        return raw.encode("utf-8")[:MAXIMUM_STREAM_BYTES]
    if isinstance(raw, dict) and work_dir is not None:
        return verify_stream_record(work_dir, raw, "ordinary stderr")
    return b""


def _inspect_reported_failure(
    work_dir: Path | None, *, expected_exit_code: int | None
) -> ReportedFailure:
    if work_dir is None or not work_dir.is_dir():
        return ReportedFailure(None, False)
    try:
        work_fd = os.open(work_dir, os.O_RDONLY | os.O_DIRECTORY)
    except OSError:
        return ReportedFailure(None, False)
    try:
        return inspect_reported_failure(work_fd, expected_exit_code=expected_exit_code)
    finally:
        os.close(work_fd)


def require_successful_completion(response: JsonObject, *, work_dir: Path | None = None) -> None:
    if response.get("status") == "cancelled":
        raise BenchmarkError("BENCH_CANCELLED", "ordinary transaction cancelled after cleanup")
    if response.get("status") == "timed_out":
        raise BenchmarkError("BENCH_ENGINE_TIMEOUT", "ordinary transaction timed out")
    if response.get("status") != "succeeded" or response.get("exit_code") != 0:
        raw_exit = response.get("exit_code")
        exit_code = raw_exit if type(raw_exit) is int else None
        base_message = (
            f"ordinary transaction did not complete (exit status {exit_code})"
            if exit_code is not None
            else "ordinary transaction did not complete"
        )
        reported = _inspect_reported_failure(work_dir, expected_exit_code=exit_code)
        code, message = classify_engine_failure(
            "BENCH_ENGINE_EXIT",
            base_message,
            exit_code,
            _read_response_stderr(response, work_dir),
            reported,
        )
        raise BenchmarkError(
            code,
            message,
            exit_status=exit_code,
            has_valid_failed_report=reported.valid_failed_report,
        )


__all__ = ["require_successful_completion"]
